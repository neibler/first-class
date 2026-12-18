"""Low-churn execution baseline; no model/observation changes."""

import numpy as np

POLICY = "executed_drift_capped_hysteresis_v1"
CASH_POLICY = "executed_drift_capped_hysteresis_cash_v2"
PRIORITY_POLICY = "executed_drift_prioritized_cash_v3"
EPS = 1e-12


def enabled(config):
    return config.get("execution_policy") in (POLICY, CASH_POLICY, PRIORITY_POLICY)


def policy_for(config):
    from .rebalancing import REBALANCE_POLICY

    policy = config.get("execution_policy", REBALANCE_POLICY)
    if policy not in (REBALANCE_POLICY, POLICY, CASH_POLICY, PRIORITY_POLICY):
        raise ValueError("Unsupported execution_policy")
    return policy


def validate(config):
    policy_for(config)
    if config.get("include_decision_state", False) and not enabled(config):
        raise ValueError("Decision-state observation requires low-churn execution")
    target_limit = config.get("max_asset_target_weight")
    if target_limit is not None and (
        config.get("execution_policy") != PRIORITY_POLICY
        or isinstance(target_limit, bool)
        or not isinstance(target_limit, (int, float))
        or not 0 < target_limit <= 1
    ):
        raise ValueError("max_asset_target_weight requires prioritized execution and a limit in (0, 1]")
    for key, default in (
        ("portfolio_distance_threshold", 0.10),
        ("max_rebalance_turnover", 0.15),
        ("buy_threshold", 0.05),
        ("sell_threshold", 0.03),
        ("turnover_penalty_lambda", 0.003),
    ):
        v = config.get(key, default)
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not np.isfinite(v)
            or not 0 <= v <= 1
        ):
            raise ValueError(f"Invalid {key}")
        if key in ("portfolio_distance_threshold", "max_rebalance_turnover") and v == 0:
            raise ValueError(f"Invalid {key}")
    if config.get("sell_threshold", 0.03) > config.get("buy_threshold", 0.05):
        raise ValueError("sell_threshold must not exceed buy_threshold")
    policy = str(config.get("risk_event_policy", "E0")).upper()
    trigger = config.get("risk_event_trigger_threshold", config.get("risk_rebalance_threshold", 0.7))
    rearm = config.get("risk_event_rearm_threshold", trigger)
    if policy not in {"E0", "E1", "E2"}:
        raise ValueError("risk_event_policy must be E0, E1 or E2")
    if (
        isinstance(trigger, bool)
        or isinstance(rearm, bool)
        or not isinstance(trigger, (int, float))
        or not isinstance(rearm, (int, float))
        or not np.isfinite([trigger, rearm]).all()
        or not 0 <= rearm <= trigger <= 1
    ):
        raise ValueError("Invalid risk_rebalance_threshold or risk event thresholds")


def weights(value):
    a = np.asarray(value, dtype=float)
    if (
        a.ndim != 1
        or not a.size
        or not np.isfinite(a).all()
        or np.any(a < 0)
        or a.sum() > 1 + EPS
    ):
        raise ValueError("Invalid actual weights")
    return a.copy()


def cash_turnover(current, target):
    """One-way weight turnover including residual cash, separate from fill fees."""
    current, target = weights(current), weights(target)
    if current.shape != target.shape:
        raise ValueError("Turnover weights shape mismatch")
    cash_before = max(0.0, 1.0 - float(current.sum()))
    cash_after = max(0.0, 1.0 - float(target.sum()))
    return float(0.5 * (np.abs(target - current).sum() + abs(cash_after - cash_before)))


def turnover(current, target, config):
    from .rebalancing import portfolio_weight_distance

    if config.get("execution_policy") in (CASH_POLICY, PRIORITY_POLICY):
        return cash_turnover(current, target)
    return portfolio_weight_distance(current, target)


def normalize_target(value):
    """Accept floating-point target roundoff, never relax actual budget checks."""
    raw = np.array(value, dtype=float, copy=True)
    if (
        raw.ndim != 1
        or not raw.size
        or not np.isfinite(raw).all()
        or np.any(raw < 0)
        or not np.isclose(raw.sum(), 1.0)
    ):
        raise ValueError("Invalid raw target weights")
    raw /= raw.sum()
    return raw


def reasons(date, previous_date, current, last, risk, mdd, config, stopped=False, risk_event=False):
    # [리밸런싱 사유 판단] 오늘 새 목표 비중을 만들지 결정한다.
    # - MDD 15% 손절이면 다른 사유보다 우선해 "mdd_stop"
    # - 매월 첫 거래일이면 "monthly"
    # - E2 정책: event_integration 에서 넘어온 risk_event=True 이면 "risk_event"
    #   (E0 구 규칙은 위험 점수가 0.70 이상인 날마다 매번 리밸런싱)
    # - 실제 비중이 마지막 목표에서 10% 이상 벗어나면 "portfolio_weight_distance"
    from .accounting import safeguard_breached
    from .rebalancing import is_monthly_rebalance_day, portfolio_weight_distance

    if stopped or safeguard_breached(mdd, config["max_drawdown"]):
        return ["mdd_stop"]
    current, last = weights(current), weights(last)
    risk = np.asarray(risk, dtype=float)
    if (
        current.shape != last.shape
        or risk.shape != current.shape
        or not np.isfinite(risk).all()
        or np.any((risk < 0) | (risk > 1))
    ):
        raise ValueError("Invalid rebalance state")
    result = []
    if is_monthly_rebalance_day(date, previous_date):
        result.append("monthly")
    if str(config.get("risk_event_policy", "E0")).upper() == "E0":
        if risk.max() >= config.get("risk_rebalance_threshold", 0.7) - EPS:
            result.append("risk_score")
    elif risk_event:
        result.append("risk_event")
    if (
        portfolio_weight_distance(current, last)
        >= config.get("portfolio_distance_threshold", 0.10) - EPS
    ):
        result.append("portfolio_weight_distance")
    return result or ["hold"]


def eligible_target(raw, current, config):
    """Apply the original entry/exit hysteresis and holdings limit."""
    # [매수 5% / 매도 3% 히스테리시스]
    # - 보유 중인 ETF: 목표 비중이 3%(sell_threshold) 이상이면 유지, 미만이면 전량 매도
    # - 미보유 ETF: 목표 비중이 5%(buy_threshold) 이상일 때만 신규 매수
    # - 3%~5% 사이 완충 구간 덕분에 같은 ETF를 사고팔기를 반복하지 않는다.
    # - 최대 보유 종목 수(max_holdings, 기본 7)와 종목당 최대 비중(max_asset_target_weight)도 여기서 적용
    raw, current = normalize_target(raw), weights(current)
    if raw.shape != current.shape or not np.isclose(raw.sum(), 1):
        raise ValueError("Invalid raw target")
    limit = config.get("max_holdings", 7)
    if limit is None:
        limit = len(current)  # Nullable schema means no holdings-count limit.
    if np.count_nonzero(current > EPS) > limit:
        raise ValueError("Existing holdings exceed max_holdings")
    held = current > EPS
    keep = held & (raw > 0) & (raw >= config.get("sell_threshold", 0.03))
    new = np.flatnonzero(~held & (raw >= config.get("buy_threshold", 0.05)))
    new = new[np.argsort(-raw[new], kind="stable")]
    keep[new[: max(0, limit - int(keep.sum()))]] = True
    desired = np.where(keep, raw, 0.0)
    if desired.sum() > 0:
        desired /= desired.sum()
    target_limit = config.get("max_asset_target_weight")
    if target_limit is not None:
        desired = cap_eligible_weights(desired, target_limit)
    return desired, new, limit


def cap_eligible_weights(desired, limit):
    """Redistribute pro rata among eligible assets until they reach their cap."""
    result = np.zeros_like(desired)
    eligible = desired > 0
    if int(eligible.sum()) * limit <= 1:
        result[eligible] = limit
        return result
    remaining = 1.0
    while eligible.any():
        proposed = desired[eligible] * (remaining / desired[eligible].sum())
        over_limit = proposed >= limit
        if not over_limit.any():
            result[eligible] = proposed
            break
        capped = np.flatnonzero(eligible)[over_limit]
        result[capped] = limit
        eligible[capped] = False
        remaining -= len(capped) * limit
    return result


def executable_target(raw, current, config):
    """Convert a fresh policy action into a feasible next-close target."""
    desired, new, limit = eligible_target(raw, current, config)
    current = weights(current)
    if config.get("execution_policy") == PRIORITY_POLICY:
        return prioritized_target(desired, current, config)
    desired_turnover = turnover(current, desired, config)
    cap = config.get("max_rebalance_turnover", 0.15)
    initial_entry_exception = (
        config.get("initial_entry_full_entry", False)
        and float(current.sum()) <= EPS
        and desired_turnover > EPS
    )
    if initial_entry_exception:
        cap = desired_turnover

    def adjust(target):
        distance = turnover(current, target, config)
        alpha = min(1.0, cap / distance) if distance > EPS else 0.0
        return current + alpha * (target - current)

    deferred = desired.copy()
    adjusted = adjust(deferred)
    # Remove only the lowest-ranked entry until partial exits fit the limit.
    for index in reversed(new):
        if np.count_nonzero(adjusted > EPS) <= limit:
            break
        deferred[index] = 0.0
        adjusted = adjust(deferred)
    # Dust liquidation consumes turnover too. Reserve its exact distance before
    # interpolation, then recheck the final executable portfolio.
    dust = (adjusted <= EPS) & (adjusted > 0)
    if dust.any():
        clean_current = current.copy()
        clean_current[dust] = 0.0
        reserved = turnover(current, clean_current, config)
        clean_target = deferred.copy()
        clean_target[dust] = 0.0
        distance = turnover(clean_current, clean_target, config)
        alpha = min(1.0, max(0.0, cap - reserved) / distance) if distance > 0 else 0.0
        adjusted = clean_current + alpha * (clean_target - clean_current)
        adjusted[adjusted <= EPS] = 0.0
    weights(adjusted)
    if np.count_nonzero(adjusted > EPS) > limit:
        raise ValueError("Executable holdings exceed max_holdings")
    if turnover(current, adjusted, config) > cap + EPS:
        raise ValueError("Executable turnover exceeds cap after dust cleanup")
    return desired, adjusted, desired_turnover


def prioritized_target(desired, current, config):
    """Use sell capacity to free slots, then fund feasible buys on the same close."""
    # [1회 회전율 상한 15%] (execution_policy = executed_drift_prioritized_cash_v3)
    # - 목표까지의 거리가 15%(max_rebalance_turnover) 이하이면 한 번에 목표로 이동
    # - 전액 현금 계좌의 첫 진입은 상한 예외(initial_entry_full_entry)
    # - 15%를 넘으면 한도 안에서 우선순위대로 거래:
    #   ① 목표에서 빠진 작은 포지션부터 매도 → ② 초과 비중 축소 → ③ 남은 한도로 매수
    desired, current = weights(desired), weights(current)
    limit = config.get("max_holdings") or len(current)
    if current.shape != desired.shape or any(
        np.count_nonzero(value > EPS) > limit for value in (current, desired)
    ):
        raise ValueError("Invalid holdings for prioritized execution")
    distance = cash_turnover(current, desired)
    cap = config.get("max_rebalance_turnover", 0.15)
    if distance <= cap or (config.get("initial_entry_full_entry", False) and current.sum() <= EPS):
        return desired, desired.copy(), distance

    # Close small positions that are excluded by the target before trimming
    # retained positions. Partial exits still occupy a slot.
    adjusted = current.copy()
    remaining = cap
    exits = np.flatnonzero((desired <= EPS) & (current > EPS))
    for index in exits[np.argsort(current[exits], kind="stable")]:
        sale = min(float(adjusted[index]), remaining)
        adjusted[index] -= sale
        remaining -= sale
        if remaining <= EPS:
            break
    cuts = np.maximum(adjusted - desired, 0.0)
    if remaining > EPS and cuts.sum() > EPS:
        adjusted -= cuts * min(1.0, remaining / cuts.sum())

    deficit = np.maximum(desired - adjusted, 0.0)
    entries = np.flatnonzero((adjusted <= EPS) & (deficit > EPS))
    entries = entries[np.argsort(-desired[entries], kind="stable")]
    slots = limit - np.count_nonzero(adjusted > EPS)
    deficit[entries[slots:]] = 0.0
    if deficit.sum() > EPS:
        budget = min(cap, max(0.0, 1.0 - adjusted.sum()))
        adjusted += deficit * min(1.0, budget / deficit.sum())
    weights(adjusted)
    if np.count_nonzero(adjusted > EPS) > limit or cash_turnover(current, adjusted) > cap + EPS:
        raise ValueError("Prioritized target exceeds execution limits")
    return desired, adjusted, distance


def execute(current, target, rate):
    """Self-financing fill: solve fees on actual bought/sold notional.

    Returned target is post-fee weight; cash funds fees. q is traded ETF
    notional / pre-trade equity, not the one-way weight-distance metric.
    """
    current, target = weights(current), weights(target)
    if not np.isfinite(rate) or not 0 <= rate < 0.5:
        raise ValueError("Invalid transaction cost rate")
    if current.shape != target.shape:
        raise ValueError("Execution weights shape mismatch")
    if np.array_equal(current, target):
        return 0.0, 0.0
    lo, hi = 0.0, 2.0
    for _ in range(70):
        q = (lo + hi) / 2
        required = float(np.abs((1 - rate * q) * target - current).sum())
        if q < required:
            lo = q
        else:
            hi = q
    q = (lo + hi) / 2
    return q, rate * q
