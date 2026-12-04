"""The AI's next decision for the saved backtest account (read-only).

The saved backtest ends on the latest input date. Its last history row holds
the account the policy would see at that close: holdings after the day's trade,
account value, running MDD and the last executed weights. Feeding that account
to predict_weights with the same data gives the decision the backtest would
make one step later, for the next trading day.

Replaying every saved row this way reproduced all 186 recorded rebalance
decisions of FINAL2026 (same reasons; model weights within 2e-5). Nothing is
stored and no session or episode state changes: this is not /optimize.
"""

import ast

import numpy as np

from .infer import predict_weights


def _weights(value):
    """History cells hold dicts written as text ("{'SPY': 0.06, ...}")."""
    return {k: float(v) for k, v in ast.literal_eval(str(value)).items()}


def backtest_end_state(history, dates):
    """The account after the last saved row, in predict_weights' state format.

    `history` is the saved policy history (one row per decision, oldest first);
    `dates` are the model input dates. The last row must close on the last date.
    """
    if history.empty:
        raise ValueError("Saved backtest has no rows")
    dates = [str(d)[:10] for d in dates]
    last = history.iloc[-1]
    today = str(last["date"])[:10]
    if today != dates[-1]:
        raise ValueError("Saved backtest does not end at the latest input date")
    start = str(history.iloc[0]["decision_date"])[:10]
    if start not in dates:
        raise ValueError("Backtest start date is not in the model input")
    traded = history["rebalanced"].astype(bool).to_numpy()
    since = (
        int(len(traded) - 1 - np.flatnonzero(traded)[-1])
        if traded.any()
        else len(traded)
    )
    stopped = bool(last["safeguard_triggered"])
    return {
        "date": today,
        # Holdings after that close's trade: the next decision starts from them.
        "weights": _weights(last["post_trade_weights"]),
        "last_executed_weights": _weights(last["last_executed_weights"]),
        "portfolio_value": float(last["portfolio_value"]),
        # The account starts at 1.0 before its first return.
        "peak_value": float(max(1.0, history["portfolio_value"].max())),
        "max_drawdown": float(last["max_drawdown"]),
        "days_since_rebalance": since,
        "episode_start_date": start,
        "episode_elapsed_bars": dates.index(today) - dates.index(start),
        "stopped": stopped,
        "safeguard_triggered": stopped,
    }


def next_plan(service):
    """The next-trading-day decision for the saved backtest account."""
    if service.config.get("model_type") == "recurrent_ppo":
        # A recurrent policy also needs its LSTM memory from the backtest run,
        # which the saved history does not keep.
        raise ValueError("Next plan is not available for recurrent models")
    if not service.histories:
        raise ValueError("No saved backtest; run evaluate --bundle first")
    history = service.histories["ppo"].reset_index(drop=True)
    state = backtest_end_state(history, service.data.dates)
    with service.lock:
        prediction = predict_weights(
            service.data, service.config, service.models, service.scaler, state
        )
    config = service.config
    current = state["weights"]
    return {
        "schema_version": "3.0",
        "model_version": service.run_id,
        "as_of": prediction["as_of_date"],
        "backtest_start_date": state["episode_start_date"],
        "status": prediction["status"],
        "rebalance_reasons": prediction["rebalance_reasons"],
        "should_rebalance": prediction["should_rebalance"],
        "max_risk_score": prediction["max_risk_score"],
        "risk_threshold": float(config.get("risk_rebalance_threshold", 0.7)),
        "portfolio_weight_distance": prediction["portfolio_weight_distance"],
        "distance_threshold": float(
            config.get(
                "portfolio_distance_threshold",
                config.get("portfolio_weight_distance_threshold", 0.1),
            )
        ),
        "current_weights": current,
        "current_cash_weight": float(np.clip(1 - sum(current.values()), 0, 1)),
        "target_weights": prediction["weights"],
        "cash_weight": prediction["cash_weight"],
        "is_order": False,
    }
