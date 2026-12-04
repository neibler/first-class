"""Same accounting and full evaluation horizon for agents and benchmarks.

【납품판 설명 · ④ 일별 재생】이 파일의 로직은 수정할 필요 없음:
  run_backtest() 는 매일 env 의 observation (이제 24차원) 과
  PredictionSession.predict → env.action_weights (이제 숫자 2개 → 비중 15개) 를 호출하므로,
  portfolio_env.py 를 교체하면 여기의 재생도 자동으로 납품판 방식으로 동작함.
  납품판 formal.py 의 replay() 에 해당.
"""

import numpy as np
import pandas as pd
from .portfolio_env import PortfolioEnv
from .accounting import equity_curve, sharpe_ratio
from .records import save_asset_history
from .rewards import calculate_reward
from .prediction import PredictionSession


def performance(frame, annual_rf=0.0):
    r = frame.portfolio_return.to_numpy(dtype=float)
    equity = equity_curve(r)
    dd = 1 - equity / np.maximum.accumulate(equity)
    std = r.std(ddof=1) if len(r) > 1 else 0.0
    traded = frame.rebalanced.astype(bool)
    executed = frame.get(
        "executed_turnover", (frame.turnover + frame.exit_turnover) * 0.5
    )
    holdings = frame.get("holdings_count")
    if holdings is None:
        columns = [c for c in frame.columns if c.startswith("held_")]
        if columns:
            held = frame[columns].apply(pd.to_numeric, errors="coerce")
            valid = np.isfinite(held).all(axis=1) & (held >= 0).all(axis=1)
            holdings = (held > 1e-12).sum(axis=1).where(valid)
    available = holdings is not None and holdings.notna().all()
    costs = float(frame.cost_amount.sum())
    reason_counts = (
        {
            reason: int(
                (
                    traded
                    & frame.rebalance_reason.fillna("")
                    .str.split("|")
                    .apply(lambda items: reason in items)
                ).sum()
            )
            for reason in (
                "monthly",
                "portfolio_weight_distance",
                "risk_score",
                "mdd_stop",
            )
        }
        if "rebalance_reason" in frame
        else {}
    )
    return {
        "rebalance_count": int(traded.sum()),
        "total_executed_turnover": float(executed.sum()),
        "average_turnover_per_rebalance": (
            float(executed.sum() / traded.sum()) if traded.any() else 0.0
        ),
        "max_turnover_per_rebalance": float(executed.max()),
        "total_transaction_cost": costs,
        "transaction_cost_initial_capital_ratio": costs,
        "transaction_cost_final_value_ratio": costs / float(equity[-1]),
        "average_holdings_count": float(holdings.mean()) if available else None,
        "min_holdings_count": int(holdings.min()) if available else None,
        "max_holdings_count": int(holdings.max()) if available else None,
        "entry_count": int(frame.get("entry_count", pd.Series(dtype=float)).sum()),
        "exit_count": int(frame.get("exit_count", pd.Series(dtype=float)).sum()),
        "rebalance_reason_counts": reason_counts,
        "days": len(r),
        "total_return": float(equity[-1] - 1),
        "annualized_return": float(equity[-1] ** (252 / len(r)) - 1),
        "annualized_volatility": float(std * np.sqrt(252)),
        "sharpe": sharpe_ratio(r, annual_rf),
        "max_drawdown": float(dd.max()),
        "total_turnover": (
            float(executed.sum())
            if "turnover_definition" in frame
            and frame.turnover_definition.eq("cash_inclusive_one_way_v2").all()
            else float((frame.turnover + frame.exit_turnover).sum())
        ),
        "total_trade_notional_ratio": float(
            (frame.turnover + frame.exit_turnover).sum()
        ),
        "total_cost_initial_capital": float(frame.cost_amount.sum()),
        "cash_days": int((frame.cash_weight == 1).sum()),
        "stop_triggered": bool((frame.stop_reason == "max_drawdown").any()),
    }


def run_backtest(data, config, start, end, models=None, scaler=None, strategy="ppo"):
    env = PortfolioEnv(data, config, start=start, end=end, scaler=scaler)
    obs, _ = env.reset(seed=config["seed"])
    initial_target = np.full(len(data.assets), 1 / len(data.assets))
    if strategy == "spy_buy_hold":
        if "SPY" not in data.assets:
            raise ValueError("SPY benchmark requires SPY in universe")
        initial_target[:] = 0
        initial_target[data.assets.index("SPY")] = 1
    predictors = [
        PredictionSession(m, config.get("model_type", "ppo")) for m in (models or [])
    ]
    while True:
        if strategy in ("ppo", "model", "recurrent_ppo", "sac", "td3"):
            if not models:
                raise ValueError("PPO models required")
            weights = np.mean(
                [predictor.predict(obs, env) for predictor in predictors],
                axis=0,
            )
            obs, _, terminated, truncated, _ = env.step_weights(weights)
        elif strategy in ("equal_rebalanced", "equal_buy_hold", "spy_buy_hold"):
            weights = initial_target
            obs, _, terminated, truncated, _ = env.step_weights(
                weights,
                execute=not (strategy.endswith("buy_hold") and env.history),
                force=not env.history,
                apply_filter=False,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        if terminated or truncated:
            break
    rows = env.history.copy()
    # Safeguard liquidates once and keeps cash (0 interest) for the remaining horizon.
    for t in range(env.t + 1, end + 1):
        row = rows[-1].copy()
        row.update(
            date=str(data.dates[t])[:10],
            execution_date=str(data.dates[t])[:10],
            return_start_date=str(data.dates[t - 1])[:10],
            new_weights_return_start_date=str(data.dates[t])[:10],
            new_weights_return_end_date=(
                str(data.dates[t + 1])[:10] if t + 1 < len(data.dates) else ""
            ),
            safeguard_triggered=True,
            decision_date=str(data.dates[t - 1])[:10],
            observation_date=str(data.dates[t - 1 - env.lag])[:10],
            portfolio_return=0.0,
            gross_return=0.0,
            turnover=0.0,
            exit_turnover=0.0,
            cost=0.0,
            exit_cost=0.0,
            cost_amount=0.0,
            executed_turnover=0.0,
            normal_executed_turnover=0.0,
            desired_turnover=0.0,
            transaction_cost=0.0,
            holdings_count=0,
            entry_count=0,
            exit_count=0,
            rebalance_trigger="mdd_stop",
            pre_trade_weights={a: 0.0 for a in data.assets},
            post_trade_weights={a: 0.0 for a in data.assets},
            normal_post_trade_weights={a: 0.0 for a in data.assets},
            executable_target_weights={a: 0.0 for a in data.assets},
            last_executed_weights_before={a: 0.0 for a in data.assets},
            last_executed_weights={a: 0.0 for a in data.assets},
            rebalanced=False,
            should_rebalance=False,
            raw_target_weights={a: 0.0 for a in data.assets},
            filtered_target_weights={a: 0.0 for a in data.assets},
            current_weights={a: 0.0 for a in data.assets},
            portfolio_weight_distance=0.0,
            max_risk_score=float(data.risk[t - 1].max()),
            rebalance_reasons=["mdd_stop"],
            rebalance_reason="mdd_stop",
            cash_weight=1.0,
            stop_reason="cash_after_stop",
            reward=0.0,
        )
        for asset in data.assets:
            for prefix in [
                "weight",
                "held",
                "previous_weight",
                "current_weight",
                "target_weight",
                "model_target_weight",
                "raw_target_weight",
                "filtered_target_weight",
                "decision_current_weight",
                "weight_change",
            ]:
                row[f"{prefix}_{asset.lower()}"] = 0.0
        row["reward"] = calculate_reward(
            config["reward"],
            0.0,
            drawdown=row["drawdown"],
            mdd=row["max_drawdown"],
            history=rows + [row],
            window=config.get("reward_window", 20),
            mdd_lambda=config.get("mdd_lambda", 0.1),
            annual_rf=config.get("risk_free_annual", 0.0),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def compare(data, config, start, end, models, scaler, output):
    output.mkdir(parents=True, exist_ok=True)
    metrics, histories = {}, {}
    strategies = ["ppo", "equal_rebalanced", "equal_buy_hold"]
    if "SPY" in data.assets:
        strategies.append("spy_buy_hold")
    for strategy in strategies:
        history = run_backtest(data, config, start, end, models, scaler, strategy)
        history.to_csv(output / f"{strategy}_history.csv", index=False)
        save_asset_history(
            history, data.assets, output / f"{strategy}_asset_history.csv"
        )
        histories[strategy] = history
        metrics[strategy] = performance(history, config["risk_free_annual"])
    pd.DataFrame(metrics).T.to_csv(output / "comparison.csv", index_label="strategy")
    return metrics, histories
