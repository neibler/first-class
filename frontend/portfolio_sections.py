"""Portfolio-wide sections for the report page and its detail pages.

The first page stays simple; trades and why the weights moved, the portfolio-wide
risk, the calculation notes and the AI's next plan live here.
"""

import streamlit as st

from frontend.api_client import APIError
from frontend.charts import drawdown_trend

# Module references, not names: pages run again on every rerun but this module
# is imported once, so call through the client modules (tests replace them there).
from frontend import insights_client, investment_client
from frontend.investment_client import InvestmentAPIError
from frontend.glossary import term
from frontend.shap_explanations import ASSET_NAMES
from frontend.ui import (
    animation,
    big_text,
    card,
    detail_link,
    down_color,
    empty_state,
    term_metric,
    up_color,
)
from frontend.weight_format import round_weights

MARKET = "S&P500"
REASONS = {
    # Policy-neutral: older bundles compare against the AI target, the low-churn
    # policy against the last executed weights.
    "portfolio_weight_distance": "비중 차이가 조정 기준 이상 벌어져서",
    "monthly": "월간 정기 점검일이라서",
    "risk_score": "뉴스 위험 점수가 기준을 넘어서",
    "mdd_stop": "손실 제한(Safe-Guard) 규칙이 발동해서",
    "hold": "조정 조건에 해당하지 않아 유지",
}


def change_rows(event):
    """Before/after rounded to whole percents that each add to 100; change = diff.

    Cash joins both sides so the columns balance even when the model holds cash.
    Rows whose displayed change is 0 are left out, so the shown changes add to 0.
    """
    items = event["changes"]
    if not items:
        return []
    before = [item["before"] for item in items]
    after = [item["after"] for item in items]
    names = [item["ticker"] for item in items] + ["현금"]
    before.append(max(0.0, 1.0 - sum(before)))
    after.append(event["cash_weight"])
    shown_before, shown_after = round_weights(before), round_weights(after)
    rows = [
        {
            "자산": name,
            "이전": f"{old}%",
            "이후": f"{new}%",
            "변화": f"{new - old:+d}%p",
        }
        for name, old, new in zip(names, shown_before, shown_after)
        if new != old
    ]
    return sorted(rows, key=lambda row: -abs(int(row["변화"][:-2])))


HISTORY_LIMIT = 500  # the API's largest page; FINAL2026 has 187 adjusted days


def load_changes():
    """Every asset's change, so the display rounding sees full before/after weights.

    Asks for the API's largest page so the trade history is complete; the
    default page of 30 dropped the older days.
    """
    try:
        return insights_client.load_rebalancing(None, limit=HISTORY_LIMIT, min_change=0)
    except APIError as exc:
        st.warning(str(exc))
        return None


def trades_card(data, changes):
    """Report card 1: how often and why the AI traded; the history is a detail page."""
    with card("report-trades"):
        st.subheader("AI는 언제, 왜 사고팔았나요?")
        if changes:
            st.markdown(
                f"평가 기간 {changes['observations']}거래일 중 "
                f"**{changes['rebalanced_days']}일** 비중을 조정했어요."
            )
            days, turnover, cost = st.columns(3)
            term_metric(
                days,
                "비중을 조정한 날",
                "비중을 조정한 날",
                f"{changes['rebalanced_days']}일",
            )
            term_metric(
                turnover,
                "하루 평균 거래 비중",
                "하루 평균 거래 비중",
                f"{changes['average_turnover']:.0%}",
            )
            spent = ((data or {}).get("metrics") or {}).get(
                "total_cost_initial_capital"
            )
            if spent is not None:
                term_metric(cost, "거래 비용 합계", "거래 비용", f"원금의 {spent:.1%}")
            if changes["events"]:
                latest = changes["events"][0]
                reasons = [REASONS.get(r, r) for r in latest["reasons"]]
                st.caption(
                    f"가장 최근 조정 {latest['date']} · {', '.join(reasons) or '기록 없음'} · "
                    "거래가 많을수록 수수료 등 비용이 커집니다."
                )
        next_plan_line()
        detail_link("trades", "날짜별 사고판 내역 · AI의 다음 계획 보기")


def next_plan_line():
    """One line of the AI's next plan on the report card; details on the trades
    page. A failure stays quiet here: the trades page shows the message."""
    try:
        plan = investment_client.load_next_plan()
    except InvestmentAPIError:
        return
    if plan["status"] == "cash_safeguard":
        text = "손실 제한 안전장치가 작동한 상태라 현금으로 둘 거예요."
    elif plan["status"] == "hold_until_rebalance":
        text = "다음 거래일에는 사고팔지 않고 지금 비중을 그대로 둘 거예요."
    else:
        reasons = [REASONS.get(r, r) for r in plan["rebalance_reasons"]]
        text = f"다음 거래일에 비중을 다시 나눌 거예요({', '.join(reasons)})."
    st.markdown(f"**AI의 다음 계획** · {text}")


def risk_card(data):
    """Report card 2: plain conclusion next to the market; numbers in a detail page."""
    with card("report-risk"):
        st.subheader("얼마나 오르내렸나요?")
        if data:
            mine = (data.get("metrics") or {}).get("annualized_volatility")
            market_value = (data.get("benchmark_metrics") or {}).get(
                "annualized_volatility"
            )
            level = compare(mine, market_value)
            if level:
                text = {
                    "less": f"{MARKET}보다 **덜**",
                    "more": f"{MARKET}보다 **더 크게**",
                    "same": f"{MARKET}과 **같은 정도로**",
                }[level]
                st.markdown(f"평가 기간 동안 내 포트폴리오는 {text} 오르내렸어요.")
            if data["stopped"] or data.get("safeguard_triggered"):
                st.warning("손실 제한 규칙(Safe-Guard)이 작동해 현금으로 바꿨어요.")
            else:
                st.caption(
                    "손실이 커지면 현금으로 바꾸는 안전장치(Safe-Guard)가 있고, "
                    "이 기간에는 작동하지 않았어요."
                )
            benchmark = data.get("benchmark_metrics") or {}
            worst, swing = st.columns(2)
            term_metric(
                worst,
                "최대 하락폭",
                "최대 하락폭",
                f"{data['display_metrics']['mdd']:.2%}",
            )
            if benchmark.get("max_drawdown") is not None:
                market(worst, loss(benchmark["max_drawdown"]))
            term_metric(
                swing,
                "변동성 · 연환산",
                "변동성",
                f"{mine:.2%}" if mine is not None else "—",
            )
            if market_value is not None:
                market(swing, f"{market_value:.2%}")
        detail_link("risk", "위험 지표 자세히 보기")


def why_changed(changes):
    with card("why"):
        st.subheader("왜 포트폴리오가 바뀌었나요?")
        if changes is None:
            return
        if not changes["events"]:
            empty_state(
                "아직 비중을 바꾼 기록이 없어요. AI가 처음 비중을 정한 뒤 그대로 두고 있는 경우예요.",
                icon="swap_horiz",
                link=(
                    "app_pages/portfolio.py",
                    "지금 포트폴리오 구성 보기",
                    "pie_chart",
                ),
            )
            return
        events = {event["date"]: event for event in changes["events"]}
        if len(events) < changes["rebalanced_days"]:
            # Only when more days exist than one page holds: say so instead of
            # presenting a cut list as the whole history.
            st.caption(
                f"비중을 조정한 {changes['rebalanced_days']}일 중 "
                f"가장 최근 {len(events)}일만 보여 줍니다."
            )
        day = st.selectbox(
            f"날짜 (최근 순 · {len(events)}일)", list(events), key="rebalance_date"
        )
        event = events[day]
        rows = change_rows(event)
        # Beginners first: why, in plain words, then what moved; numbers below.
        st.markdown(f"💬 {plain_reason(event['reasons'])}")
        for line in moved_lines(rows):
            st.markdown(line)
        if rows:
            # Same rounded numbers as the table, drawn as bars that move from
            # before to after (played once per date in a session).
            animation("weight_move")(
                data={
                    "id": day,
                    "rows": [
                        {
                            "label": weight_label(row["자산"]),
                            "before": int(row["이전"][:-1]),
                            "after": int(row["이후"][:-1]),
                        }
                        for row in rows
                    ],
                    "big": big_text(),
                },
                key="weight_move",
                height="content",
            )
        with st.expander("자세히 보기 · 날짜별 비중 표"):
            if rows:
                st.dataframe(colored_changes(rows), hide_index=True, height="content")
            else:
                st.caption("표시 기준으로 비중이 바뀐 자산이 없습니다.")
            st.caption(
                f"{event['decision_date']} 장 마감 정보로 결정하고 {day}에 반영한 비중입니다. "
                "이전·이후 비중은 각각 합계 100%가 되도록 반올림하고, 변화는 그 차이입니다. "
                "표시상 변화가 없는 자산은 생략합니다."
            )


# The recorded rebalance reason, as one sentence a beginner can read. Same
# facts as REASONS (report card), only worded as a full sentence.
PLAIN_REASONS = {
    "monthly": "한 달에 한 번 하는 정기 점검일이라 비중을 다시 맞췄어요.",
    "risk_score": "뉴스 위험이 기준을 넘어서, 위험을 줄이려고 비중을 다시 나눴어요.",
    # Policy-neutral like REASONS: low-churn compares with the last trade, not
    # the AI target.
    "portfolio_weight_distance": "비중 차이가 조정 기준보다 커져서 다시 맞췄어요.",
    "mdd_stop": "손실이 커져서 안전장치(Safe-Guard)가 작동해 현금으로 바꿨어요.",
}
MOVED_SHOWN = 2  # names per line; the rest is counted ("외 1개")


def colored_changes(rows):
    """The change table with +%p in red and -%p in blue (display only)."""
    import pandas as pd

    def tone(value):
        if value.startswith("+"):
            return f"color: {up_color()}; font-weight: 600"
        if value.startswith("-"):
            return f"color: {down_color()}; font-weight: 600"
        return ""

    return pd.DataFrame(rows).style.map(tone, subset=["변화"])


def plain_reason(reasons):
    sentences = [PLAIN_REASONS.get(r, f"기록된 조정 이유: {r}") for r in reasons]
    return " ".join(sentences) or "이날 조정 이유는 기록되지 않았어요."


def weight_label(name):
    """'금(GLD)' for an ETF, '현금' for cash."""
    return name if name == "현금" else f"{ASSET_NAMES.get(name, name)}({name})"


def moved_lines(rows):
    """'늘린 자산' / '줄인 자산' from the displayed table rows, largest first.

    Uses the table's own rounded changes, so the lines never disagree with it.
    """
    if not rows:
        return ["표시할 만큼 바뀐 자산은 없어요."]

    def line(mark, title, names):
        shown = ", ".join(weight_label(n) for n in names[:MOVED_SHOWN])
        more = f" 외 {len(names) - MOVED_SHOWN}개" if len(names) > MOVED_SHOWN else ""
        return f"{mark} **{title}** {shown}{more}"

    change = {row["자산"]: int(row["변화"][:-2]) for row in rows}
    ups = [n for n in change if change[n] > 0]  # rows are already largest first
    downs = [n for n in change if change[n] < 0]
    lines = []
    # Korean convention: red = 늘림(상승), blue = 줄임(하락); the marks keep the
    # meaning for readers who cannot tell the colors apart.
    if ups:
        lines.append(line(":red[▲]", "늘린 자산", ups))
    if downs:
        lines.append(line(":blue[▼]", "줄인 자산", downs))
    return lines


def assumptions(data):
    result = data["display_metrics"]
    with st.expander("계산 기준과 원자료 (검증용)"):
        st.caption("숫자를 직접 확인하려는 분을 위한 계산 기준과 날짜별 원자료입니다.")
        st.write(
            "서버에 저장된 모델 평가 결과입니다. 합성 데이터 결과는 실제 투자 성능을 뜻하지 않습니다."
        )
        st.write(
            f"연 {data['periods_per_year']} 거래일, "
            f"연 무위험 수익률 {data['annual_risk_free_rate']:.1%}. "
            "Sharpe는 비용 차감 후 단순수익률 기준이며 서버 계산값을 표시합니다."
        )
        st.write(
            "최대 하락폭과 낙폭은 음수로 표시합니다. "
            "모든 기준 전략에도 같은 손실 제한 규칙을 적용합니다. 보유 비중에는 현금이 포함됩니다."
        )
        st.dataframe(
            result["path"],
            hide_index=True,
            column_config={
                "date": "날짜",
                "portfolio": st.column_config.NumberColumn(
                    "포트폴리오", format="percent"
                ),
                "benchmark": st.column_config.NumberColumn(
                    "벤치마크", format="percent"
                ),
                "drawdown": st.column_config.NumberColumn("낙폭", format="percent"),
            },
        )


# The next plan's trade reasons, said as what the AI is about to do.
NEXT_REASONS = {
    "monthly": "한 달에 한 번 하는 정기 점검일이라 비중을 다시 맞출 거예요.",
    "risk_score": "뉴스 위험이 기준을 넘어서, 위험을 줄이려고 비중을 다시 나눌 거예요.",
    "portfolio_weight_distance": "비중 차이가 조정 기준보다 커져서 다시 맞출 거예요.",
}


def plan_rows(plan):
    """Current → planned weights as the trade table's rows (same rounding)."""
    event = {
        "changes": [
            {
                "ticker": ticker,
                "before": weight,
                "after": plan["target_weights"][ticker],
            }
            for ticker, weight in plan["current_weights"].items()
        ],
        "cash_weight": plan["cash_weight"],
    }
    return change_rows(event)


def hold_reasons(plan):
    """Why no trade: each trading condition the server checked, with its numbers."""
    return [
        "월간 정기 점검일이 아니에요.",
        f"뉴스 위험 점수가 {plan['max_risk_score']:.2f}로 기준"
        f"({plan['risk_threshold']:.1f})보다 낮아요.",
        f"마지막으로 맞춘 비중과의 차이가 {plan['portfolio_weight_distance']:.1%}로 "
        f"기준({plan['distance_threshold']:.0%})보다 작아요.",
    ]


def next_plan():
    """The AI's next-trading-day decision, continuing the backtest account.

    Replaces the old fresh-cash preview: a new empty account always waited in
    cash, and that rule was never the account the results describe. The server
    replays the saved account; nothing is recomputed or ordered here.
    """
    with card("next-plan"):
        st.subheader("AI의 다음 계획")
        try:
            plan = investment_client.load_next_plan()
        except InvestmentAPIError as exc:
            st.caption(str(exc))
            return
        st.caption(
            f"{plan['backtest_start_date']} ~ {plan['as_of']} 운용한 계좌를 그대로 이어서 "
            "계산한 다음 거래일 계획이에요. 결과(수익)는 아직 알 수 없고, 실제 주문은 나가지 않아요."
        )
        if plan["status"] == "cash_safeguard":
            st.markdown(
                "💬 손실 제한 안전장치(Safe-Guard)가 작동한 상태라 현금으로 둘 거예요."
            )
            return
        if plan["status"] == "hold_until_rebalance":
            st.markdown(
                "💬 다음 거래일에는 사고팔지 않고 지금 비중을 그대로 둘 거예요."
            )
            st.caption("이유: " + " ".join(hold_reasons(plan)))
            return
        reasons = [
            NEXT_REASONS.get(r, f"기록된 조정 이유: {r}")
            for r in plan["rebalance_reasons"]
        ]
        st.markdown(
            "💬 " + (" ".join(reasons) or "다음 거래일에 비중을 다시 나눌 거예요.")
        )
        rows = plan_rows(plan)
        for line in moved_lines(rows):
            st.markdown(
                line.replace("늘린 자산", "늘릴 자산").replace("줄인 자산", "줄일 자산")
            )
        if rows:
            animation("weight_move")(
                data={
                    "id": f"next-{plan['as_of']}",
                    "rows": [
                        {
                            "label": weight_label(row["자산"]),
                            "before": int(row["이전"][:-1]),
                            "after": int(row["이후"][:-1]),
                        }
                        for row in rows
                    ],
                    "big": big_text(),
                },
                key="next_plan_move",
                height="content",
            )


def loss(value):
    """Server loss sizes are positive; show them as negative like MDD.

    VaR/CVaR turn negative when even the worst days of the window were gains;
    that is shown as a gain, never as a loss amount.
    """
    if value is None:
        return "계산 불가"
    if value < 0:
        return f"손실 없음 · +{-value:.2%}"
    return "0.00%" if value == 0 else f"{-value:.2%}"


def market(column, text):
    """Show the market's value for the same metric right under it."""
    column.caption(f"{MARKET} {text}")


def compare(mine, market_value):
    """'less' / 'more' than the market, by plain size (no "about the same" band:
    nobody chose one). 'same' only when exactly equal. None when either is
    missing or the market value is 0 or below (no loss to compare against)."""
    if mine is None or market_value is None or market_value <= 0:
        return None
    if mine == market_value:
        return "same"
    return "less" if mine < market_value else "more"


def risk_summary(drop, swing):
    """One line: how far it fell and how much it swung, next to the market."""
    drops = {
        "less": "덜 떨어지고",
        "same": "같은 정도로 떨어지고",
        "more": "더 떨어지고",
    }
    swings = {
        "less": "덜 오르내렸어요",
        "same": "같은 정도로 오르내렸어요",
        "more": "더 크게 오르내렸어요",
    }
    if drop and swing:
        return f"{MARKET}과 비교하면 {drops[drop]}, {swings[swing]}."
    if drop:
        alone = {
            "less": "덜 떨어졌어요",
            "same": "같은 정도로 떨어졌어요",
            "more": "더 떨어졌어요",
        }
        return f"{MARKET}과 비교하면 {alone[drop]}."
    if swing:
        return f"{MARKET}과 비교하면 {swings[swing]}."
    return None


def meaning(column, level, less, same, more):
    """One plain line under a metric: what the number means next to the market."""
    if level:
        column.caption("👉 " + {"less": less, "same": same, "more": more}[level])


def daily_loss():
    """VaR/CVaR shown directly: the underlined terms explain them on hover, so
    the old fold-out and its explanation paragraph are gone."""
    try:
        tail = insights_client.load_risk()
    except APIError as exc:
        st.caption(str(exc))
        return
    # The period first, so the numbers below are read against it.
    st.caption(
        f"VaR·CVaR: {tail['start']}~{tail['as_of']} "
        f"{tail['observations']}거래일 실제 수익률 기준"
    )
    risk_label = f"{tail['level']:.0%}"
    mine, spy = tail["portfolio"], tail["benchmark_risk"]
    var, cvar = st.columns(2)
    term_metric(var, f"나쁜 날 하루 손실 · VaR {risk_label}", "VaR", loss(mine["var"]))
    market(var, loss(spy["var"]))
    meaning(
        var,
        compare(mine["var"], spy["var"]),
        f"나쁜 날 하루 손실이 {MARKET}보다 작았어요.",
        f"나쁜 날 하루 손실이 {MARKET}과 같았어요.",
        f"나쁜 날 하루 손실이 {MARKET}보다 컸어요.",
    )
    term_metric(
        cvar, f"아주 나쁜 날 평균 손실 · CVaR {risk_label}", "CVaR", loss(mine["cvar"])
    )
    market(cvar, loss(spy["cvar"]))
    meaning(
        cvar,
        compare(mine["cvar"], spy["cvar"]),
        f"아주 나쁜 날 평균 손실도 {MARKET}보다 작았어요.",
        f"아주 나쁜 날 평균 손실은 {MARKET}과 같았어요.",
        f"아주 나쁜 날 평균 손실은 {MARKET}보다 컸어요.",
    )


def portfolio_risk(data):
    """Portfolio-wide risk next to the market, then the drawdown trend."""
    result = data["display_metrics"]
    benchmark = data.get("benchmark_metrics") or {}
    start, end = data["returns"][0]["date"], data["as_of"]
    volatility = (data.get("metrics") or {}).get("annualized_volatility")
    market_mdd = benchmark.get("max_drawdown")
    market_volatility = benchmark.get("annualized_volatility")
    with card("risk-now"):
        st.subheader("시장과 비교한 위험도")
        # One plain line first; the numbers below carry no extra sentences.
        summary = risk_summary(
            compare(abs(result["mdd"]), abs(market_mdd) if market_mdd else None),
            compare(volatility, market_volatility),
        )
        if summary:
            st.info(summary)
        # The portfolio page lets the user pick a shorter period; this page
        # always uses the whole evaluation, so the dates stay visible.
        st.caption(
            f"평가 기간 전체({start} ~ {end}) 기준 · {term('현재 낙폭')}만 마지막 날 · "
            f"숫자 아래 회색 글씨는 {MARKET} · 점선 밑줄 용어에 마우스를 올리면 뜻이 보여요",
            unsafe_allow_html=True,
        )
        if data["stopped"] or data.get("safeguard_triggered"):
            st.warning("손실 제한 안전장치(Safe-Guard)가 작동해 현금으로 바꿨어요.")
        else:
            st.success(
                "Safe-Guard 미작동 · 손실 제한 안전장치는 이 기간에 작동하지 않았어요."
            )
        worst, now, swing = st.columns(3)
        term_metric(worst, "최대 하락폭 · MDD", "MDD", f"{result['mdd']:.2%}")
        if market_mdd is not None:
            market(worst, loss(market_mdd))
        term_metric(now, "현재 낙폭", "현재 낙폭", f"{result['current_drawdown']:.2%}")
        term_metric(
            swing,
            "변동성 · 연환산",
            "변동성",
            f"{volatility:.2%}" if volatility is not None else "—",
        )
        if market_volatility is not None:
            market(swing, f"{market_volatility:.2%}")
        daily_loss()

    with card("drawdown"):
        st.subheader("하락폭 추이")
        st.caption(
            f"{term('하락폭')}은 내 돈이 가장 많았던 때보다 "
            "그날 얼마나 줄어 있었는지예요.",
            unsafe_allow_html=True,
        )
        st.caption(
            "예: 최고 110만 원이었다가 그날 99만 원이면 −10%, "
            "0%는 최고 기록을 새로 쓴 날이에요."
        )
        st.altair_chart(drawdown_trend(result["path"]), theme=None, width="stretch")
