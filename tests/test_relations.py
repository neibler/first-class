"""ETF relationship words (beginner card) and the server's correlation map."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.performance.correlation import correlation_matrix
from frontend.relations_text import (
    apart_groups,
    conclusion,
    has_final,
    josa,
    mix_sentence,
    opposite_title,
    partners,
    top_partners,
)


def test_korean_particles_follow_the_last_syllable():
    assert josa("금", "과", "와") == "금과"
    assert josa("미국 대형주", "과", "와") == "미국 대형주와"
    assert josa("반도체", "은", "는") == "반도체는"
    assert has_final("S&P500")  # 오백: '백' has a final consonant


def row(name, value, kind="ETF"):
    return {"name": name, "type": kind, "correlation": value, "strength": "s"}


@pytest.mark.parametrize(
    "opposite,title,ending",
    [
        (-0.5, "반대로 움직여요", "서로 버텨 줘서 흔들림이 줄어요."),
        (0.1, "따로 움직여요", "따로 움직이는 자산을 함께 담으면 흔들림이 줄어요."),
        (0.4, "그나마 덜 같이 움직여요", "흔들림이 크게 줄지는 않아요."),
    ],
)
def test_conclusion_depends_on_the_least_related_etf(opposite, title, ending):
    together, other = partners([row("SPY", 0.9), row("GLD", opposite)])
    assert (together["name"], other["name"]) == ("SPY", "GLD")
    assert opposite_title(other) == title
    assert conclusion("QQQ", together, other).endswith(ending)


def test_negative_or_weak_etfs_never_fill_the_together_column():
    rows = [row("SPY", 0.9), row("TLT", -0.35)]
    together, apart = top_partners(rows, count=2)
    assert [r["name"] for r in together] == ["SPY"]
    assert [r["name"] for r in apart] == ["TLT"]
    together, apart = top_partners([row("GLD", 0.1), row("TLT", -0.5)], count=2)
    assert together == [] and [r["name"] for r in apart] == ["TLT", "GLD"]


def test_each_apart_etf_sits_under_its_own_direction():
    # 0.95, 0.90, 0.80, -0.35: the apart column holds -0.35 and 0.80. The 0.80
    # ETF must not be listed under "반대로 움직여요".
    rows = [row("SPY", 0.95), row("QQQ", 0.9), row("SMH", 0.8), row("TLT", -0.35)]
    _, apart = top_partners(rows, count=2)
    groups = [
        (title, [r["name"] for r in items]) for title, items in apart_groups(apart)
    ]
    assert groups == [
        ("반대로 움직여요", ["TLT"]),
        ("그나마 덜 같이 움직여요", ["SMH"]),
    ]


@pytest.mark.parametrize(
    "rows,expected",
    [
        # The only ETF is negative: it is not "같이" and "반대로" at once.
        (
            [row("TLT", -0.5)],
            "뚜렷하게 같이 움직이는 ETF가 없고, 미국 장기국채와 반대로",
        ),
        (
            [row("GLD", 0.1), row("SHY", 0.05)],
            "다른 ETF들과 뚜렷하게 같이 움직이지 않아요",
        ),
    ],
)
def test_no_clear_partner_is_never_called_together(rows, expected):
    together, opposite = partners(rows)
    assert expected in conclusion("QQQ", together, opposite)


def test_no_etf_partner_means_no_conclusion():
    assert partners([row("vix_change", -0.8, "macro")]) == (None, None)
    assert conclusion("QQQ", None, None) is None


def test_mix_sentence_bands():
    assert "섞은 효과가 작은" in mix_sentence(0.7, "강한 관계")
    assert "섞은 효과가 보통" in mix_sentence(0.5, "보통 관계")
    assert "섞은 효과가 큰" in mix_sentence(0.1, "매우 약한 관계")


def market(window=60):
    rng = np.random.default_rng(3)
    base = rng.normal(size=window + 5)
    returns = np.column_stack(
        [
            base,
            base * 0.9 + rng.normal(scale=0.1, size=window + 5),
            -base,
            np.zeros(window + 5),
        ]
    )
    return SimpleNamespace(
        dates=np.datetime64("2026-01-01") + np.arange(window + 5),
        assets=["AAA", "BBB", "CCC", "FLAT"],
        returns=returns,
    )


def test_matrix_and_portfolio_average():
    result = correlation_matrix(market(), 60, None, {"AAA": 0.5, "BBB": 0.5, "XYZ": 1})
    matrix = np.array(
        [[np.nan if v is None else v for v in r] for r in result["matrix"]]
    )
    assert matrix[0, 1] > 0.9 and matrix[0, 2] == pytest.approx(-1)
    # A flat series has no correlation at all.
    assert np.isnan(matrix[3]).all() and np.isnan(matrix[:, 3]).all()
    mix = result["portfolio"]
    # Unknown tickers are ignored; two held ETFs give one pair.
    assert mix["holdings"] == ["AAA", "BBB"] and mix["pairs"] == 1
    assert mix["average_correlation"] == pytest.approx(matrix[0, 1])


@pytest.mark.parametrize("size", [1e200, 1e-200, 1.0])
def test_weight_scale_never_changes_or_breaks_the_average(size):
    expected = correlation_matrix(market(), 60, None, {"AAA": 1, "BBB": 1})
    result = correlation_matrix(market(), 60, None, {"AAA": size, "BBB": size})
    assert result["portfolio"]["average_correlation"] == pytest.approx(
        expected["portfolio"]["average_correlation"]
    )


def test_one_holding_or_flat_pairs_give_no_portfolio_average():
    assert correlation_matrix(market(), 60, None, {"AAA": 1})["portfolio"] is None
    assert (
        correlation_matrix(market(), 60, None, {"AAA": 1, "FLAT": 1})["portfolio"]
        is None
    )


def test_invalid_window_or_short_history_is_refused():
    with pytest.raises(ValueError):
        correlation_matrix(market(), 61)
    with pytest.raises(ValueError):
        correlation_matrix(market(window=10), 60)


@pytest.mark.parametrize(
    "holdings,expected",
    [
        # Holdings failed to load: never claim only one ETF is held.
        (None, "보유 비중을 불러오지 못해"),
        # Two ETFs held but no average (e.g. a flat series): data, not holdings.
        ([("SPY", 0.5), ("TLT", 0.5)], "상관 자료가 부족해"),
        # Truly one ETF held: the holding-count explanation.
        ([("SPY", 1.0)], "ETF를 하나만"),
    ],
)
def test_missing_average_says_why(monkeypatch, holdings, expected):
    from streamlit.testing.v1 import AppTest

    from frontend import correlation_client, investment_client
    from frontend.api_client import APIError

    def portfolio(observations=None):
        if holdings is None:
            raise investment_client.InvestmentAPIError("보유 비중 없음")
        return {"assets": [{"ticker": t, "weight": w} for t, w in holdings]}

    def correlations(*args, **kwargs):
        raise APIError("test: no analysis")

    grid = {
        "portfolio": None,
        "tickers": ["SPY", "TLT"],
        "matrix": [[1.0, -0.3], [-0.3, 1.0]],
        "window_start": "2026-01-01",
        "date": "2026-03-31",
    }
    monkeypatch.setattr(investment_client, "load_portfolio", portfolio)
    monkeypatch.setattr(
        correlation_client, "load_correlation_matrix", lambda *a, **k: grid
    )
    monkeypatch.setattr(correlation_client, "load_correlations", correlations)
    page = AppTest.from_file("frontend/app.py", default_timeout=20).run()
    page.switch_page("app_pages/relations.py").run()
    assert not page.exception
    shown = " ".join(e.value for e in page.info)
    assert expected in shown
