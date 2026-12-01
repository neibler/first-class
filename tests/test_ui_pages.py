import re

import pytest
from streamlit.testing.v1 import AppTest

from frontend import api_client, performance_client, statistics_client


@pytest.fixture
def page(monkeypatch):
    def no_backtest():
        raise performance_client.PerformanceAPIError(
            "백테스트 분석 결과가 아직 준비되지 않았습니다."
        )

    monkeypatch.setattr(performance_client, "get_backtest", no_backtest)

    from frontend import shap_client
    from tests.test_model_shap import payload

    monkeypatch.setattr(shap_client, "load_model_shap", lambda model: payload(model))
    monkeypatch.setattr(
        statistics_client,
        "get_statistics",
        lambda: statistics_client.StatisticsResult([]),
    )
    monkeypatch.setattr(
        api_client,
        "get_health",
        lambda: api_client.HealthStatus(status="ok", model_loaded=False),
    )
    # Never the live API: with Docker running it would answer for real.
    from frontend import investment_client

    def no_plan():
        raise investment_client.InvestmentAPIError("다음 계획 없음(테스트)")

    monkeypatch.setattr(investment_client, "load_next_plan", no_plan)
    return AppTest.from_file("frontend/app.py", default_timeout=10).run()


def test_menu_pages_and_detail_pages(page):
    assert not page.exception
    assert page.title[0].value == "포트폴리오"
    assert [link.label for link in page.get("page_link")] == [
        "포트폴리오",
        "ETF 분석",
        "운용 리포트",
        "AI 도우미",
    ]
    # (page, title, links): 4 menu links + detail links on menu pages,
    # or + 1 back link on detail pages.
    for slug, title, links in [
        ("correlation", "ETF 분석", 7),
        ("report", "운용 리포트", 8),
        ("research", "AI 도우미", 4),
        ("performance", "강화학습 성과", 5),
        ("shap", "AI 판단 근거", 5),
        ("price", "가격·지표 상세", 5),
        ("relations", "자산 관계 상세", 5),
        ("trades", "사고판 내역", 5),
        ("risk", "위험 지표 상세", 5),
        ("anova", "ANOVA 검증", 5),
    ]:
        page.switch_page(f"app_pages/{slug}.py").run()
        assert not page.exception, slug
        assert page.title[0].value == title
        assert len(page.get("page_link")) == links, slug
        assert any(e.label == "API 준비 상태" for e in page.expander)
        if slug == "research":
            assert page.text_area(key="research_question")
            assert page.date_input(key="research_date")
        elif slug == "performance":
            assert "백테스트 분석 결과" in page.warning[0].value
            assert page.button(key="refresh_performance")
        elif slug == "anova":
            assert page.info[0].value == "표시할 통계 검증 결과가 없습니다."
            assert page.button(key="refresh_statistics")
    page.switch_page("app_pages/portfolio.py").run()
    assert page.title[0].value == "포트폴리오"
    assert len(page.get("page_link")) == 4


def test_portfolio_shows_only_the_current_state(page):
    # Three result numbers; volatility and drawdown details live in the report.
    assert [m.label for m in page.metric] == [
        "누적 수익률",
        "Sharpe Ratio · 위험 대비 수익",
        "최대 하락폭 · MDD",
    ]
    assert page.metric[2].value.startswith("-")
    titles = [h.value for h in page.subheader]
    assert titles == ["누적 수익률", "포트폴리오 구성", "핵심 지표"]
    assert not page.expander or all(e.label == "API 준비 상태" for e in page.expander)


def test_trades_page_shows_rebalancing_changes_from_the_api(page):
    page.switch_page("app_pages/trades.py").run()
    assert not page.exception
    assert page.selectbox(key="rebalance_date").value == "2026-09-30"
    text = " ".join(m.value for m in page.markdown)
    # Beginners read why and what first; the table sits behind "자세히 보기".
    # Policy-neutral: low-churn compares with the last trade, not the AI target.
    assert "💬 비중 차이가 조정 기준보다 커져서 다시 맞췄어요." in text
    # Same rounded changes as the table: +34 GLD, +27 EFA, +4 SMH / -36 SHY ...
    # Korean convention: red ▲ = 늘림, blue ▼ = 줄임.
    assert ":red[▲] **늘린 자산** 금(GLD), 미국 외 선진국 주식(EFA) 외 1개" in text
    assert ":blue[▼] **줄인 자산** 미국 단기국채(SHY), 산업금속(DBB) 외 1개" in text
    details = next(e for e in page.expander if e.label.startswith("자세히 보기"))
    assert details.label == "자세히 보기 · 날짜별 비중 표"
    assert [d for d in details.dataframe]
    table = next(d.value for d in page.dataframe if "변화" in d.value.columns)
    assert list(table["자산"]) == ["SHY", "GLD", "EFA", "DBB", "TIP", "SMH"]
    assert list(table["변화"]) == ["-36%p", "+34%p", "+27%p", "-24%p", "-5%p", "+4%p"]
    # Shown before/after each add up to 100%, and the shown changes to 0%p.
    percent = [int(v[:-1]) for v in table["이전"]], [int(v[:-1]) for v in table["이후"]]
    assert sum(percent[0]) == 100 and sum(percent[1]) == 100
    assert sum(int(v[:-2]) for v in table["변화"]) == 0
    page.selectbox(key="rebalance_date").select("2026-09-29").run()
    assert any("비중이 바뀐 자산이 없습니다" in c.value for c in page.caption)
    text = " ".join(m.value for m in page.markdown)
    assert "💬 한 달에 한 번 하는 정기 점검일이라 비중을 다시 맞췄어요." in text
    assert "표시할 만큼 바뀐 자산은 없어요." in text
    assert not any(e.label == "오늘 새로 시작한다면? (참고용)" for e in page.expander)


def test_report_answers_three_questions(page):
    page.switch_page("app_pages/report.py").run()
    assert not page.exception
    assert [h.value for h in page.subheader] == [
        "AI는 언제, 왜 사고팔았나요?",
        "얼마나 오르내렸나요?",
        "단순한 방법보다 나았나요?",
    ]
    text = " ".join(m.value for m in page.markdown)
    assert "**187일** 비중을 조정했어요" in text
    # 13% against the market's 12.22%: plain size, no "about the same" band.
    assert "S&P500보다 **더 크게** 오르내렸어요" in text
    assert "**+4.7%**" in text and "**+12.4%**" in text
    assert [m.label for m in page.metric] == [
        "비중을 조정한 날",
        "하루 평균 거래 비중",
        "거래 비용 합계",
        "최대 하락폭",
        "변동성 · 연환산",
    ]
    assert page.metric[2].value == "원금의 19.7%"
    links = [link.label for link in page.get("page_link")][4:]
    assert links == [
        "날짜별 사고판 내역 · AI의 다음 계획 보기",
        "위험 지표 자세히 보기",
        "다른 전략과 자세히 비교하기",
        "차이가 통계적으로 의미 있는지 보기 (ANOVA)",
    ]


def test_report_survives_missing_rebalancing(page, monkeypatch):
    from frontend import insights_client

    def unavailable(*args, **kwargs):
        raise api_client.APIError("비중 변화 기록을 불러오지 못했습니다.")

    monkeypatch.setattr(insights_client, "load_rebalancing", unavailable)
    page.switch_page("app_pages/report.py").run()
    assert not page.exception
    assert any("비중 변화 기록" in w.value for w in page.warning)
    assert page.metric, "The risk card must still render"
    assert len(page.get("page_link")) == 8, "Detail pages stay reachable"


def test_risk_page_shows_only_portfolio_wide_risk(page):
    page.switch_page("app_pages/risk.py").run()
    assert not page.exception
    assert [m.label for m in page.metric] == [
        "최대 하락폭 · MDD",
        "현재 낙폭",
        "변동성 · 연환산",
        "나쁜 날 하루 손실 · VaR 95%",
        "아주 나쁜 날 평균 손실 · CVaR 95%",
    ]
    assert page.metric[0].value.startswith("-")
    assert [m.value for m in page.metric[3:]] == ["-1.47%", "-1.87%"]
    # Risk detail page of the report: portfolio-wide only, plus the assumptions.
    assert [h.value for h in page.subheader] == ["시장과 비교한 위험도", "하락폭 추이"]
    assert not page.selectbox, "No ETF selection on the risk page"
    market = [c.value for c in page.caption if c.value.startswith("S&P500 ")]
    # MDD, volatility, VaR, CVaR in card order; market MDD is negative like ours.
    assert market == [
        "S&P500 -7.31%",
        "S&P500 12.22%",
        "S&P500 -1.42%",
        "S&P500 -1.72%",
    ]
    assert any("Safe-Guard 미작동" in s.value for s in page.success)
    assert len(page.get("vega_lite_chart")) == 1
    # One short summary first, by plain size (fixture: both a little above the
    # market; there is no "about the same" band any more).
    assert [i.value for i in page.info] == [
        "S&P500과 비교하면 더 떨어지고, 더 크게 오르내렸어요."
    ]
    # The period stays visible in one line, since the portfolio page can differ.
    # 현재 낙폭 is an underlined glossary term inside that line.
    period = next(c.value for c in page.caption if c.value.startswith("평가 기간 전체"))
    assert period.startswith("평가 기간 전체(2026-01-01 ~ 2026-06-30) 기준 · ")
    assert '>현재 낙폭<span class="fc-tip"' in period
    assert "</span></span>만 마지막 날" in period
    assert "숫자 아래 회색 글씨는 S&P500" in period
    readings = [c.value for c in page.caption if c.value.startswith("👉")]
    # No sentences under the three main numbers; under VaR·CVaR only the
    # market comparison.
    assert readings == [
        "👉 나쁜 날 하루 손실이 S&P500보다 컸어요.",
        "👉 아주 나쁜 날 평균 손실은 S&P500보다 컸어요.",
    ]
    # The drawdown chart says whose drawdown it is ("하락폭" is an underlined term).
    assert any(
        '>하락폭<span class="fc-tip"' in c.value
        and "</span></span>은 내 돈이 가장 많았던 때보다" in c.value
        for c in page.caption
    )
    # The underlined terms explain the numbers: no money examples, no ? help,
    # and VaR·CVaR are shown directly instead of folded away.
    assert not any("1,000만 원이었다면" in c.value for c in page.caption)
    assert not any(m.help for m in page.metric)
    assert any(e.label == "계산 기준과 원자료 (검증용)" for e in page.expander)
    assert not any("VaR·CVaR" in e.label for e in page.expander)
    labels = " ".join(h.proto.body for h in page.get("html"))
    # Each term opens by keyboard or tap too (tabindex), not only by hover,
    # and points at its own meaning box (aria-describedby → id).
    assert 'class="fc-term" tabindex="0" aria-describedby="fc-tip-' in labels
    assert ">나쁜 날 하루 손실 · VaR 95%<span" in labels


def test_gain_only_var_is_not_shown_as_a_loss(page, monkeypatch):
    from frontend import insights_client
    from tests.investment_ui_fixtures import RISK

    gains = {**RISK, "portfolio": {"var": -0.004, "cvar": -0.002}}
    monkeypatch.setattr(insights_client, "load_risk", lambda observations=None: gains)
    page.switch_page("app_pages/risk.py").run()
    assert not page.exception
    assert [m.value for m in page.metric[3:]] == [
        "손실 없음 · +0.40%",
        "손실 없음 · +0.20%",
    ]


def test_anova_waiting_notice_names_the_operator_step(page, monkeypatch):
    from frontend import statistics_client

    def pending():
        raise statistics_client.StatisticsPendingError(
            "통계 분석 결과가 아직 준비되지 않았습니다."
        )

    monkeypatch.setattr(statistics_client, "get_statistics", pending)
    page.switch_page("app_pages/anova.py").run()
    assert not page.exception
    assert any("아직 준비되지" in w.value for w in page.warning)
    notice = " ".join(c.value for c in page.caption)
    assert "운영 담당" in notice and "아직 지원하지 않아" in notice
    # No command that cannot analyze the shared serving bundle.
    assert "run_analysis" not in notice


def test_risk_page_survives_missing_backtest(page, monkeypatch):
    from frontend import investment_client

    def no_portfolio(*args, **kwargs):
        raise investment_client.InvestmentAPIError(
            "투자 분석 결과를 불러오지 못했습니다."
        )

    monkeypatch.setattr(investment_client, "load_portfolio", no_portfolio)
    page.switch_page("app_pages/risk.py").run()
    assert not page.exception
    assert page.warning
    assert not page.metric and not page.get("vega_lite_chart")
    page.switch_page("app_pages/report.py").run()
    assert not page.exception
    assert len(page.get("page_link")) == 8, "Comparison and ANOVA stay reachable"


def test_etf_analysis_answers_three_questions(page, monkeypatch):
    from frontend import correlation_client

    def unavailable(*args, **kwargs):
        raise api_client.APIError("자산 관계를 불러오지 못했습니다.")

    monkeypatch.setattr(correlation_client, "load_correlations", unavailable)
    page.switch_page("app_pages/correlation.py").run()
    page.selectbox(key="correlation_asset").set_value("QQQ").run()
    assert not page.exception
    assert [h.value for h in page.subheader] == [
        "AI는 왜 이 비중을 정했나요?",
        "가격은 어떻게 움직였나요?",
        "다른 자산과 같이 움직이나요?",
    ]
    captions = " ".join(c.value for c in page.caption)
    # The AI card shows the latest monthly decision, not the period below.
    assert "2025-01-03 결정 기준 (가장 최근)" in captions
    assert "저장된 2개 결정일의 판단도 볼 수 있습니다" in captions
    assert "한 달에 한 번" not in captions and "월별" not in captions
    assert page.selectbox(key="correlation_window").label == "가격·관계 분석 기간"
    links = [link.label for link in page.get("page_link")]
    assert links[4:] == [
        "AI 판단 근거 자세히 보기 · 지난 결정일도 보기",
        "가격·지표(RSI·MACD) 자세히 보기",
        "전문가용 자세히 보기 · 관계 지도와 내 포트폴리오",
    ]
    # The detail page opens on the same ETF and returns to ETF analysis.
    page.switch_page("app_pages/shap.py").run()
    assert not page.exception
    assert page.selectbox(key="shap_asset").value == "QQQ"
    assert "ETF 분석 화면으로 돌아가기" in [
        link.label for link in page.get("page_link")
    ]
    # A date chosen there survives going back and forth.
    page.selectbox(key="shap_date").set_value("2025-01-02").run()
    page.switch_page("app_pages/correlation.py").run()
    assert page.selectbox(key="correlation_asset").value == "QQQ"
    page.switch_page("app_pages/shap.py").run()
    assert page.selectbox(key="shap_date").value == "2025-01-02"
    # An ETF without saved decisions says so instead of failing.
    page.switch_page("app_pages/correlation.py").run()
    page.selectbox(key="correlation_asset").set_value("SMH").run()
    assert not page.exception
    assert any("SMH의 AI 판단 기록이 없습니다" in i.value for i in page.info)


RELATIONS = {
    "ticker": "QQQ",
    "window": 60,
    "status": "ok",
    "message": None,
    "relationships": [],
    "all_relationships": [
        {
            "name": "SPY",
            "type": "ETF",
            "correlation": 0.9,
            "strength": "매우 강한 관계",
        },
        {"name": "TLT", "type": "ETF", "correlation": -0.35, "strength": "약한 관계"},
        # Macros are not ETFs to hold, so they never become the "partner".
        {"name": "vix_change", "type": "macro", "correlation": -0.8, "strength": "x"},
    ],
}


def test_relations_card_gives_one_conclusion_and_two_names(page, monkeypatch):
    from frontend import correlation_client

    monkeypatch.setattr(
        correlation_client, "load_correlations", lambda *a, **k: RELATIONS
    )
    page.switch_page("app_pages/correlation.py").run()
    page.selectbox(key="correlation_asset").set_value("QQQ").run()
    assert not page.exception
    text = [m.value for m in page.markdown]
    assert (
        "기술주는 미국 대형주와 같이, 미국 장기국채와 반대로 움직이는 편이에요. "
        "반대로 움직이는 자산을 함께 담으면 서로 버텨 줘서 흔들림이 줄어요."
    ) in text
    assert "**같이 움직여요**" in text and "**반대로 움직여요**" in text
    # Each name sits in its own column: TLT (-0.35) never under "같이".
    together, opposite = text.index("**같이 움직여요**"), text.index(
        "**반대로 움직여요**"
    )
    spy = text.index("미국 대형주(SPY) · 매우 강한 관계")
    tlt = text.index("미국 장기국채(TLT) · 약한 관계")
    assert together < spy < opposite < tlt


def test_shared_choice_wins_over_a_stale_widget_value(page):
    # What the portfolio composition click stores before opening ETF analysis.
    page.session_state["etf_choice"] = "QQQ"
    page.switch_page("app_pages/correlation.py").run()
    assert not page.exception
    assert page.selectbox(key="correlation_asset").value == "QQQ"


def test_etf_analysis_survives_missing_shap(page, monkeypatch):
    from frontend import shap_client

    def no_shap(model):
        raise api_client.APIError("실제 SHAP 결과를 불러오지 못했습니다.")

    monkeypatch.setattr(shap_client, "load_model_shap", no_shap)
    page.switch_page("app_pages/correlation.py").run()
    assert not page.exception
    assert any("SHAP 결과" in w.value for w in page.warning)
    assert any("가격은 어떻게 움직였나요?" in h.value for h in page.subheader)


def test_risk_page_keeps_other_cards_when_var_is_missing(page, monkeypatch):
    from frontend import insights_client

    def unavailable(*args, **kwargs):
        raise api_client.APIError("위험 지표(VaR·CVaR)를 불러오지 못했습니다.")

    monkeypatch.setattr(insights_client, "load_risk", unavailable)
    page.switch_page("app_pages/risk.py").run()
    assert not page.exception
    assert len(page.metric) == 3
    assert any("위험 지표(VaR·CVaR)" in c.value for c in page.caption)


def test_price_story_and_price_detail_page(page, monkeypatch):
    from frontend import correlation_client

    def unavailable(*args, **kwargs):
        raise api_client.APIError("자산 관계를 불러오지 못했습니다.")

    monkeypatch.setattr(correlation_client, "load_correlations", unavailable)
    page.switch_page("app_pages/correlation.py").run()
    assert not page.exception
    # One plain sentence and one chart on the main page.
    assert len(page.get("vega_lite_chart")) == 1
    assert "가격이 **0.4% 내렸습니다.**" in " ".join(m.value for m in page.markdown)
    page.switch_page("app_pages/price.py").run()
    assert not page.exception
    assert len(page.get("vega_lite_chart")) == 3
    titles = [h.value for h in page.subheader]
    # RSI title uses the same one decimal as the sentence under it.
    assert "RSI · 현재 48.8" in titles and "MACD · 현재 +1.30" in titles
    captions = " ".join(c.value for c in page.caption)
    # Escaped so Markdown shows the dollar signs instead of a formula.
    assert "가격 \\$762.63 · 기간 첫날 \\$765.61" in captions
    assert "70 이상이면" in captions
    # Each chart starts with what it is and what today's value means.
    text = [m.value for m in page.markdown]
    assert sum(t.startswith("**이게 뭔가요?**") for t in text) == 3
    # The subheader rounds RSI to a whole number; the example keeps one decimal.
    assert any(
        re.fullmatch(
            r"\*\*지금은\?\*\* 현재 (48\.[5-9]|49\.[0-4])은\(는\) "
            r"30~70 사이라 한쪽으로 크게 쏠리지 않은 중립 구간이에요\.",
            t,
        )
        for t in text
    )
    assert any(t.startswith("**지금은?** 현재 +1.30은(는) 0보다 커서") for t in text)


@pytest.mark.parametrize(
    "value,shown,word",
    [
        (70, "70.0", "과매수"),
        (30, "30.0", "과매도"),
        (50, "50.0", "중립"),
        (69.9, "69.9", "중립"),
        # Within 0.05 of a line: the zone follows the one-decimal value shown.
        (69.97, "70.0", "과매수"),
        (30.04, "30.0", "과매도"),
    ],
)
def test_rsi_example_never_shows_a_threshold_it_is_not_on(value, shown, word):
    from frontend.guide import rsi_example

    text = rsi_example(value)
    # The number shown and the zone words always agree.
    assert text.startswith(f"현재 {shown}은(는)") and word in text


def test_tiny_macd_is_not_shown_as_zero():
    from frontend.guide import macd_example

    assert macd_example(0.004).startswith("현재 +0.0040은(는) 0보다 아주 조금 커서")
    assert macd_example(-0.004).startswith("현재 -0.0040은(는) 0보다 아주 조금 작아서")
    assert macd_example(1.3).startswith("현재 +1.30은(는) 0보다 커서")


def test_asset_detail_has_etf_intro_for_every_asset():
    from frontend.guide import ETF_GUIDE
    from frontend.shap_explanations import ASSET_NAMES

    assert set(ETF_GUIDE) == set(ASSET_NAMES)
    assert all(
        text.endswith("예요.") or text.endswith("요.") for text in ETF_GUIDE.values()
    )


def test_period_and_shap_filters_change_results(page):
    period = page.selectbox(key="period")
    # Months that fit inside the fixture's daily returns, then the whole period.
    assert period.options == ["1개월", "3개월", "6개월", "전체"]
    assert period.value == "전체"
    before = page.metric[0].value
    period.set_value("3개월").run()
    assert not page.exception
    assert page.metric[0].value != before
    page.switch_page("app_pages/shap.py").run()
    page.button(key="shap_details_button").click().run()
    before = str(page.dataframe[0].value)
    page.selectbox(key="shap_asset").set_value("QQQ").run()
    page.selectbox(key="shap_date").set_value("2025-01-02").run()
    assert not page.exception
    assert str(page.dataframe[0].value) != before


def test_real_shap_unavailable_has_no_sample_fallback(page, monkeypatch):
    from frontend import shap_client

    def unavailable(model):
        raise api_client.APIError("실제 SHAP 결과를 불러오지 못했습니다.")

    monkeypatch.setattr(shap_client, "load_model_shap", unavailable)
    page.switch_page("app_pages/shap.py").run()
    assert not page.exception
    assert page.error
    assert not page.dataframe
    assert page.button(key="retry_shap")


def test_portfolio_api_failure_is_visible(page, monkeypatch):
    from frontend import investment_client

    def unavailable(*args, **kwargs):
        raise investment_client.InvestmentAPIError(
            "투자 분석 결과를 불러오지 못했습니다."
        )

    monkeypatch.setattr(investment_client, "load_portfolio", unavailable)
    page.switch_page("app_pages/portfolio.py").run()
    assert not page.exception
    assert page.error
    assert not page.metric
    assert len(page.get("page_link")) == 4


def test_shap_raw_features_are_opt_in_and_correlation_separate(page):
    page.switch_page("app_pages/shap.py").run()
    assert not page.exception
    assert not page.dataframe
    assert not page.get("progress")
    assert not any("이번 결정에서" in c.value for c in page.caption)
    page.button(key="shap_details_button").click().run()
    assert not page.exception
    assert "macro_vix" in str(page.dataframe[2].value)
    assert "absolute contribution (%p)" in page.dataframe[2].value.columns
    assert any("Rolling Correlation" in c.value for c in page.caption)
    page.button(key="shap_details_button").click().run()
    assert not page.dataframe


def test_shap_market_state_and_raw_detail_values(page, monkeypatch):
    import math
    from frontend import shap_client
    from tests.test_model_shap import payload

    data = payload()
    features = ["log_return_lag_0_gld", "rsi_div_100_gld", "macro_vix"]
    data["features"] = features
    row = data["assets"]["SPY"]["decisions"][-1]
    row.update(
        feature_values_raw=[9.0, 0.31, -8.0],
        shap_values=[0.03, 0.02, -0.01],
        final_value=0.14,
    )
    row["market_context"] = {
        "source": "verified_market_data",
        "as_of": row["date"],
        "values": dict(zip(features, [math.log(0.98), 0.31, 20.0])),
        "previous_values": {},
        "comparison_date": None,
    }
    monkeypatch.setattr(shap_client, "load_model_shap", lambda model: data)
    page.switch_page("app_pages/shap.py").run()
    assert not page.exception
    captions = " ".join(c.value for c in page.caption)
    assert "수익률 -2.00%" in captions and "RSI 31" in captions
    assert not page.dataframe
    page.button(key="shap_details_button").click().run()
    assert not page.exception
    raw = page.dataframe[2].value
    assert raw["raw feature"].tolist() == features
    assert raw["model input value"].tolist() == [9.0, 0.31, -8.0]
    assert raw["shap value"].tolist() == [0.03, 0.02, -0.01]
    assert "낮추는 방향" in str(page.dataframe[0].value["설명"].tolist())


def test_shap_contributions_are_not_trade_directions(page):
    page.switch_page("app_pages/shap.py").run()
    assert not page.exception
    # Base -> effect of the signals -> AI target; no trade record, no trade line.
    assert [m.label for m in page.metric] == [
        "기준 비중",
        "신호들의 효과",
        "AI 목표 비중",
    ]
    assert not any("실제 운용" in c.value for c in page.caption)
    assert any(h.value == "이 화면 읽는 법" for h in page.subheader)
    page.button(key="shap_details_button").click().run()
    assert any(m.label == "SHAP 기준 비중" for m in page.metric)


@pytest.mark.parametrize(
    "before,target,direction",
    [(0.3, 0.14, "감소"), (0.1, 0.14, "증가"), (0.14, 0.14, "유지")],
)
def test_decision_focused_shap_ui(page, monkeypatch, before, target, direction):
    from frontend import shap_client
    from tests.test_model_shap import payload

    data = payload()
    data["features"] = ["macd_gld", "macro_vix"]
    row = data["assets"]["SPY"]["decisions"][-1]
    row.update(shap_values=[0.06, -0.02], final_value=0.14)
    row["execution_context"] = {
        "previous_weight": before,
        "target_weight": target,
        "current_weight": target,
        "traded": before != target,
        "execution_date": "2025-01-06",
    }
    monkeypatch.setattr(shap_client, "load_model_shap", lambda model: data)
    page.switch_page("app_pages/shap.py").run()
    assert not page.exception
    assert page.metric[2].value == "14.0%"
    captions = " ".join(x.value for x in page.caption)
    assert f"실제 운용: 거래 전 {before:.1%} → 거래 후 14.0%" in captions
    displayed = " ".join(x.value for x in page.markdown)
    assert "시장 변동성" in displayed and "금(GLD) 관련 신호" in displayed
    assert "+6.0%p" in displayed and "-2.0%p" in displayed
    page.button(key="shap_details_button").click().run()
    assert not page.exception
    assert f"비중 {direction} 목표" in " ".join(x.value for x in page.caption)
    assert any(m.label == "SHAP 기준 비중" for m in page.metric)
    assert "macd_gld" in page.dataframe[2].value["raw feature"].tolist()
    assert page.dataframe[2].value["shap value"].tolist() == [0.06, -0.02]
    assert len(page.dataframe[0].value) == 2
    assert any(e.label == "나머지 요인 보기" for e in page.expander)


def test_portfolio_composition_lists_only_held_assets(page, monkeypatch):
    import json

    from frontend import investment_client

    original = investment_client.load_portfolio

    def with_unheld(observations=None):
        data = original(observations)
        data["assets"] = data["assets"] + [
            {"ticker": "ZERO", "name": "미보유", "weight": 0.0}
        ]
        return data

    monkeypatch.setattr(investment_client, "load_portfolio", with_unheld)
    page.switch_page("app_pages/portfolio.py").run()
    assert not page.exception
    # Donut and its weight table are one chart sharing hover and click.
    spec = json.loads(page.get("vega_lite_chart")[0].proto.spec)
    assert "ZERO" not in json.dumps(spec)
    assert [p["name"] for p in spec["params"]] == ["hover", "pick"]
    assert any("보유하지 않은 자산 1개는 생략" in c.value for c in page.caption)
    assert any("누르면 어떤 ETF인지" in c.value for c in page.caption)


def test_cash_pick_explains_cash_without_etf_link(page, monkeypatch):
    from frontend import investment_client

    original = investment_client.load_portfolio

    def with_cash(observations=None):
        data = original(observations)
        data["assets"] = data["assets"] + [
            {"ticker": "CASH", "name": "현금", "weight": 0.05}
        ]
        return data

    monkeypatch.setattr(investment_client, "load_portfolio", with_cash)
    # What a click on the cash slice sends back through the chart selection.
    page.session_state["allocation_chart"] = {
        "selection": {"pick": [{"ticker": "CASH"}]}
    }
    page.run()
    assert not page.exception
    assert "**현금**" in [m.value for m in page.markdown]
    assert len(page.get("page_link")) == 4, "No ETF-analysis link for cash"
    assert "etf_choice" not in page.session_state


def test_shap_baseline_is_the_reference_input_output(page):
    page.switch_page("app_pages/shap.py").run()
    howto = " ".join(m.value for m in page.markdown)
    assert "학습 기간 입력값의 평균을 넣었을 때" in howto
    assert "평소" not in howto


def test_etf_pick_shows_intro_and_opens_etf_analysis(page):
    page.session_state["allocation_chart"] = {
        "selection": {"pick": [{"ticker": "SPY"}]}
    }
    page.run()
    assert not page.exception
    assert page.get("page_link")[-1].label == "SPY ETF 분석에서 더 보기"
    assert page.session_state["etf_choice"] == "SPY"
    page.switch_page("app_pages/correlation.py").run()
    assert page.selectbox(key="correlation_asset").value == "SPY"


def test_etf_without_decisions_keeps_the_shared_choice(page):
    page.switch_page("app_pages/correlation.py").run()
    page.selectbox(key="correlation_asset").set_value("SMH").run()
    page.switch_page("app_pages/shap.py").run()
    assert not page.exception
    # No silent fallback to another ETF, and the request is not overwritten.
    assert page.selectbox(key="shap_asset").value is None
    assert any("SMH의 AI 판단 기록이 없습니다" in i.value for i in page.info)
    assert page.session_state["etf_choice"] == "SMH"
    page.switch_page("app_pages/correlation.py").run()
    assert page.selectbox(key="correlation_asset").value == "SMH"
    # Picking an ETF that has decisions there becomes the shared choice.
    page.switch_page("app_pages/shap.py").run()
    page.selectbox(key="shap_asset").set_value("QQQ").run()
    assert not page.exception
    assert page.session_state["etf_choice"] == "QQQ"
    page.switch_page("app_pages/correlation.py").run()
    assert page.selectbox(key="correlation_asset").value == "QQQ"


def test_trade_history_asks_for_every_day_and_says_when_cut(page, monkeypatch):
    from frontend import insights_client
    from tests.investment_ui_fixtures import REBALANCING

    calls = []

    def history(observations=None, limit=30, min_change=None):
        calls.append(limit)
        return REBALANCING

    monkeypatch.setattr(insights_client, "load_rebalancing", history)
    page.switch_page("app_pages/trades.py").run()
    assert not page.exception
    assert calls == [500], "The whole evaluation fits in one page"
    # The fixture lists 2 of its 187 adjusted days, so the cut is stated.
    assert any("187일 중 가장 최근 2일만" in c.value for c in page.caption)


def test_chart_tooltips_show_the_date_as_received():
    from frontend.charts import asset_return, drawdown_trend, indicator_line

    row = {"date": "2026-01-06", "cumulative_return": 0.0, "close": 1.0, "rsi": 50.0}
    for chart in (
        asset_return([row]),
        indicator_line([row], "rsi", "RSI", [30]),
        drawdown_trend([{"date": "2026-01-06", "drawdown": 0.0}]),
    ):
        spec = chart.to_dict()
        layers = spec.get("layer", [spec])
        tooltips = [
            t for layer in layers for t in layer.get("encoding", {}).get("tooltip", [])
        ]
        dates = [t for t in tooltips if t["field"] == "date"]
        assert dates and all(t["type"] == "nominal" for t in dates)


def test_return_fills_meet_the_line_where_it_crosses_zero():
    """+10% then -10%: the line is 0% halfway, so both fills get a 0% point
    there; same-sign days get none, and the server rows are unchanged."""
    from frontend.charts import with_zero_crossings

    rows = [
        {"date": "2025-01-01", "cumulative_return": 0.10},
        {"date": "2025-01-03", "cumulative_return": -0.10},
        {"date": "2025-01-04", "cumulative_return": -0.05},
    ]
    points = with_zero_crossings(rows)
    assert points == [
        {"date": "2025-01-01", "cumulative_return": 0.10},
        {"date": "2025-01-02T00:00:00Z", "cumulative_return": 0.0},
        {"date": "2025-01-03", "cumulative_return": -0.10},
        {"date": "2025-01-04", "cumulative_return": -0.05},
    ]
    assert len(rows) == 3


def test_drawdown_chart_explains_daily_drawdown_not_mdd():
    from frontend.glossary import TERMS

    assert TERMS["하락폭"] != TERMS["최대 하락폭"]
    assert "그날" in TERMS["하락폭"]


def test_report_card_shows_the_next_plan_in_one_line(page, monkeypatch):
    from frontend import investment_client

    plan = {"status": "target_proposal", "rebalance_reasons": ["monthly"]}
    monkeypatch.setattr(investment_client, "load_next_plan", lambda: plan)
    page.switch_page("app_pages/report.py").run()
    assert not page.exception
    text = " ".join(m.value for m in page.markdown)
    assert (
        "**AI의 다음 계획** · 다음 거래일에 비중을 다시 나눌 거예요"
        "(월간 정기 점검일이라서)." in text
    )
    plan.update(status="hold_until_rebalance", rebalance_reasons=["hold"])
    page.run()
    text = " ".join(m.value for m in page.markdown)
    assert "**AI의 다음 계획** · 다음 거래일에는 사고팔지 않고" in text
