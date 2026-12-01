"""Run-scoped session errors in the client, and the next-plan card that replaced
the fresh-cash preview on the trades page."""

import httpx
import pytest
from streamlit.testing.v1 import AppTest
from frontend import investment_client as client, api_client

UNKNOWN = "Unknown inference session; create a session first"


def response(status, body):
    return httpx.Response(
        status, json=body, request=httpx.Request("POST", "http://api/optimize")
    )


def test_unknown_session_is_typed_client_error(monkeypatch):
    monkeypatch.setattr(
        httpx, "request", lambda *a, **kw: response(422, {"detail": UNKNOWN})
    )
    with pytest.raises(client.InvestmentAPIError) as caught:
        client.optimize(session_token="old")
    assert type(caught.value).__name__ == "UnknownInvestmentSessionError"


@pytest.mark.parametrize(
    "status,body",
    [
        (422, {"detail": "Invalid weights"}),
        (503, {"detail": UNKNOWN}),
        (422, {"detail": [{"msg": UNKNOWN}]}),
        (422, []),
        (422, {"detail": "Unknown inference session OTHER"}),
    ],
)
def test_other_responses_remain_generic(monkeypatch, status, body):
    monkeypatch.setattr(httpx, "request", lambda *a, **kw: response(status, body))
    with pytest.raises(client.InvestmentAPIError) as caught:
        client.optimize(session_token="old")
    assert type(caught.value) is client.InvestmentAPIError


def prepare_page(monkeypatch, http):
    """Trades page with an empty history; every server call goes to `http`."""
    monkeypatch.setattr(
        api_client,
        "get_health",
        lambda: api_client.HealthStatus(status="ok", model_loaded=True),
    )
    from frontend import insights_client

    monkeypatch.setattr(
        insights_client,
        "load_rebalancing",
        lambda *a, **kw: {
            "observations": 0,
            "rebalanced_days": 0,
            "average_turnover": 0.0,
            "events": [],
        },
    )
    monkeypatch.setattr(httpx, "request", http)
    app = AppTest.from_file("frontend/app.py", default_timeout=20).run()
    app.switch_page("app_pages/trades.py").run()
    assert not app.exception
    return app


def plan(**changes):
    body = {
        "schema_version": "3.0",
        "model_version": "test",
        "as_of": "2026-09-30",
        "backtest_start_date": "2025-12-31",
        "status": "hold_until_rebalance",
        "rebalance_reasons": ["hold"],
        "should_rebalance": False,
        "max_risk_score": 0.55,
        "risk_threshold": 0.7,
        "portfolio_weight_distance": 0.003,
        "distance_threshold": 0.1,
        "current_weights": {"SPY": 0.6, "GLD": 0.0},
        "current_cash_weight": 0.4,
        "target_weights": {"SPY": 0.6, "GLD": 0.0},
        "cash_weight": 0.4,
        "is_order": False,
    }
    body.update(changes)
    return body


def serve(body, calls):
    def http(method, url, **kw):
        calls.append(url.rsplit("/", 1)[-1])
        return httpx.Response(200, json=body, request=httpx.Request(method, url))

    return http


def text_of(app):
    return " ".join([m.value for m in app.markdown] + [c.value for c in app.caption])


def test_next_plan_hold_says_why_with_the_server_numbers(monkeypatch):
    calls = []
    app = prepare_page(monkeypatch, serve(plan(), calls))
    assert "AI의 다음 계획" in [h.value for h in app.subheader]
    text = text_of(app)
    assert "사고팔지 않고 지금 비중을 그대로 둘 거예요" in text
    assert "0.55" in text and "0.7" in text and "0.3%" in text and "10%" in text
    assert "2025-12-31 ~ 2026-09-30" in text and "실제 주문은 나가지 않아요" in text
    # Read-only: the old fresh-cash preview (sessions, /optimize) is gone.
    assert "next-plan" in calls
    assert not {"optimize", "inference-sessions"} & set(calls)
    assert not any(b.label == "목표 비중 계산" for b in app.button)


def test_next_plan_trade_lists_assets_to_raise_and_cut(monkeypatch):
    body = plan(
        status="target_proposal",
        rebalance_reasons=["monthly"],
        should_rebalance=True,
        target_weights={"SPY": 0.3, "GLD": 0.5},
        cash_weight=0.2,
    )
    app = prepare_page(monkeypatch, serve(body, []))
    text = text_of(app)
    assert "정기 점검일이라 비중을 다시 맞출 거예요" in text
    assert "늘릴 자산" in text and "금(GLD)" in text
    assert "줄일 자산" in text and "미국 대형주(SPY)" in text


def test_next_plan_error_is_a_quiet_note(monkeypatch):
    def http(method, url, **kw):
        return httpx.Response(
            422, json={"detail": "x"}, request=httpx.Request(method, url)
        )

    app = prepare_page(monkeypatch, http)
    assert not app.exception
    assert "투자 분석 결과를 불러오지 못했습니다" in text_of(app)
