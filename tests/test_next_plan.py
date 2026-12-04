"""The next plan continues the saved backtest account; it never starts from cash."""

import threading
from types import SimpleNamespace

import pandas as pd
import pytest

from backend.investment_ai import next_plan as module

DATES = ["2025-12-31", "2026-01-02", "2026-01-05", "2026-01-06"]


def history():
    held = "{'SPY': 0.6, 'GLD': 0.0}"
    return pd.DataFrame(
        {
            "decision_date": ["2025-12-31", "2026-01-02", "2026-01-05"],
            "date": ["2026-01-02", "2026-01-05", "2026-01-06"],
            "rebalanced": [False, True, False],
            "post_trade_weights": ["{'SPY': 0.0, 'GLD': 0.0}", held, held],
            "last_executed_weights": ["{'SPY': 0.0, 'GLD': 0.0}", held, held],
            "portfolio_value": [1.0, 1.02, 0.99],
            "max_drawdown": [0.0, 0.0, 0.0294],
            "safeguard_triggered": [False, False, False],
        }
    )


def test_end_state_is_the_last_rows_account():
    state = module.backtest_end_state(history(), DATES)
    assert state == {
        "date": "2026-01-06",
        "weights": {"SPY": 0.6, "GLD": 0.0},
        "last_executed_weights": {"SPY": 0.6, "GLD": 0.0},
        "portfolio_value": 0.99,
        "peak_value": 1.02,
        "max_drawdown": 0.0294,
        "days_since_rebalance": 1,
        "episode_start_date": "2025-12-31",
        "episode_elapsed_bars": 3,
        "stopped": False,
        "safeguard_triggered": False,
    }


def test_end_state_refuses_a_backtest_that_ends_on_another_day():
    with pytest.raises(ValueError, match="latest input date"):
        module.backtest_end_state(history(), DATES + ["2026-01-07"])
    with pytest.raises(ValueError, match="no rows"):
        module.backtest_end_state(history().iloc[:0], DATES)


def test_next_plan_feeds_that_account_to_the_model(monkeypatch):
    seen = {}

    def predict(data, config, models, scaler, state):
        seen["state"] = state
        return {
            "as_of_date": "2026-01-06",
            "status": "hold_until_rebalance",
            "rebalance_reasons": ["hold"],
            "should_rebalance": False,
            "max_risk_score": 0.55,
            "portfolio_weight_distance": 0.003,
            "weights": state["weights"],
            "cash_weight": 0.4,
        }

    monkeypatch.setattr(module, "predict_weights", predict)
    service = SimpleNamespace(
        config={
            "model_type": "ppo",
            "risk_rebalance_threshold": 0.7,
            "portfolio_distance_threshold": 0.1,
        },
        histories={"ppo": history()},
        data=SimpleNamespace(dates=DATES),
        models=[],
        scaler=None,
        lock=threading.Lock(),
        run_id="test",
    )
    plan = module.next_plan(service)
    assert seen["state"]["weights"] == {"SPY": 0.6, "GLD": 0.0}  # not empty cash
    assert plan["status"] == "hold_until_rebalance"
    assert plan["current_cash_weight"] == pytest.approx(0.4)
    assert plan["risk_threshold"] == 0.7 and plan["distance_threshold"] == 0.1
    assert plan["backtest_start_date"] == "2025-12-31"
    assert plan["is_order"] is False


def test_recurrent_models_are_refused():
    service = SimpleNamespace(config={"model_type": "recurrent_ppo"})
    with pytest.raises(ValueError, match="recurrent"):
        module.next_plan(service)
