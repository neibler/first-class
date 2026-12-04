"""Daily close-to-close accounting with delayed observations and explicit cash stop.

████████████████████████████████████████████████████████████████████████████
██  【이 파일은 납품판 기준으로 수정됨】읽는 방법
██
██  ✂️ 「삭제 · GitHub 원본」 상자: 원래 코드. 이미 제거했고 비교용 주석으로만 남김
██  ✅ 「추가 · 납품판」 상자: 새로 넣은 납품판 로직. 줄마다 한국어 설명 포함
██
██  바꾼 세 가지:
██    ① AI 출력: 숫자 15개 → 숫자 2개 (주식 다이얼, 원자재 다이얼), action_weights 참고
██    ② AI 입력: 수백 차원 원시 데이터 → 24차원 그룹 요약, observation_at 참고
██    ③ 보상: 수익률 − 낙폭 → 「AI가 아무것도 안 하는」 그림자 계좌보다 더 번 부분, step 참고
██  바꾸지 않은 것: 실행기 step_weights 의 매매·수수료·손절 규칙 (두 버전 공통)
████████████████████████████████████████████████████████████████████████████
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from . import baseline_execution as baseline
from .rewards import calculate_reward, canonical_reward, relative_log_reward
from .accounting import safeguard_breached
# ✅【추가 · 납품판】그룹 분류, 추세 점수, 숫자 2개 → 비중 15개, 24차원 입력
from .group_features import GroupFeatures, STATE_NAMES, TREND_HISTORY_DAYS, ZERO_ACTION
from .settings import risk_score_enabled
from .episode_clock import rebalance_phase
from .rebalancing import (
    get_rebalance_reasons,
    validate_rebalancing,
    filter_target_weights,
    portfolio_weight_distance,
    MIN_WEIGHT_THRESHOLD,
)
# ✅【추가 · 실행 규칙】E2 뉴스 위험 이벤트 (ETF별 0.70 발생 / 0.65 해제)
from .event_integration import PerEtfEventState, event_configuration


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self, data, config, start=None, end=None, scaler=None, training=False,
        features=None, is_shadow=False,
    ):
        super().__init__()
        self.data, self.config, self.scaler = data, config, scaler
        self.training = training
        self.include_risk_score = risk_score_enabled(config)
        self.lookback = int(config["lookback"])
        self.lag = 0
        if (
            config.get("observation_lag", 0) != 0
            or config.get("execution_delay", 1) != 1
        ):
            raise ValueError("Use schema v3 timing: observe t, execute t+1")
        # ┏━━━━━━━━━━━━━━━━━━ ✂️【삭제 · GitHub 원본】━━━━━━━━━━━━━━━━━━
        # ┃ self.minimum_start = self.lookback - 1 + self.lag
        # ┃   (원래는 20일 이력만 있으면 시작 가능)
        # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】━━━━━━━━━━━━━━━━━━━━━━━━━━
        # ┃ 추세 점수는 최대 126일을 보므로 최소 126일 이력이 쌓여야 시작 가능
        self.minimum_start = max(self.lookback - 1 + self.lag, TREND_HISTORY_DAYS)
        # ┃ 그룹·추세 점수는 한 번만 계산; 그림자 계좌는 그대로 공유해 중복 계산하지 않음
        self.features = features if features is not None else GroupFeatures(data)
        # ┃ is_shadow=True 는 「AI가 아무것도 안 하는」 그림자 계좌 자신을 뜻하며, 그림자를 또 만들지 않음
        self.is_shadow = is_shadow
        self.shadow = None
        self.approved = None     # 지난번 승인된 목표 비중 (24차원 입력에 사용)
        self.decision_t = None   # AI에게 마지막으로 입력을 보여 준 날짜
        # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self.start = self.minimum_start if start is None else int(start)
        self.end = len(data.dates) - 1 if end is None else int(end)
        if (
            self.lookback < 1
            or self.lag < 0
            or not self.minimum_start <= self.start < self.end < len(data.dates)
        ):
            raise ValueError("Invalid lookback/start/end")
        validate_rebalancing(config)
        # Preserve the trained observation feature; it no longer gates trading.
        self.period = int(config.get("rebalance_days", 1))
        self.rate = (config["transaction_cost_bps"] + config["slippage_bps"]) / 10000
        if (
            self.period < 1
            or not 0 <= self.rate < 0.5
            or not 0 < config["max_drawdown"] < 1
        ):
            raise ValueError("Invalid costs, rebalance period or drawdown")
        self.n_assets = len(data.assets)
        # ┏━━━━━━━━━━━━━━━━━━ ✂️【삭제 · GitHub 원본】━━━━━━━━━━━━━━━━━━
        # ┃ ① AI 출력 15개 (ETF마다 1개)
        # ┃ self.action_space = spaces.Box(-1, 1, (self.n_assets,), dtype=np.float32)
        # ┃
        # ┃ ② AI 입력: ETF별 20일 수익률 + RSI + MACD + 보유 비중 + 거시 지표 + 뉴스 점수 + 낙폭 등
        # ┃ # Three state features: current drawdown, running MDD, rebalance phase.
        # ┃ size = (
        # ┃     (self.lookback + 3 + int(self.include_risk_score)) * self.n_assets
        # ┃     + len(data.macros)
        # ┃     + 3
        # ┃ )
        # ┃ self.observation_space = spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)
        # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】━━━━━━━━━━━━━━━━━━━━━━━━━━
        # ┃ ① AI는 숫자 2개만 출력: [주식 다이얼, 원자재 다이얼], 범위 −1 ~ +1
        self.action_space = spaces.Box(-1, 1, (2,), dtype=np.float32)
        # ┃ ② AI 입력은 24차원 고정 (이름은 group_features.STATE_NAMES 참고)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (len(STATE_NAMES),), dtype=np.float32
        )
        # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self.done = True
        # ✅【추가 · 실행 규칙】E2 이벤트 설정 (config 의 risk_event_policy, 기본 E0)
        self.event_configuration = event_configuration(config)
        self.event_state = PerEtfEventState(data.assets, self.event_configuration)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = self.start
        if self.training and self.config.get("random_start", True):
            upper = max(
                self.start + 1, self.end - self.config.get("min_episode_days", 60)
            )
            self.t = int(self.np_random.integers(self.start, upper))
        self.episode_start = self.t
        self.weights = np.zeros(
            self.n_assets
        )  # initial capital is cash; charge first entry
        self.last_executed_weights = self.weights.copy()
        self.value = self.peak = 1.0
        self.drawdown = self.mdd = 0.0
        self.safeguard_triggered = False
        self.history = []
        self.done = False
        # ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】━━━━━━━━━━━━━━━━━━━━━━━━━━
        # ┃ 새 에피소드: 아직 승인된 목표가 없음
        self.approved = None
        # ┃ ✅【추가 · 실행 규칙】E2 래치 상태를 에피소드 시작일 이전 이력으로 미리 채움
        self.event_state = PerEtfEventState(self.data.assets, self.event_configuration)
        if self.t > 0:
            self.event_state.prime(self.data.dates[: self.t], self.data.risk[: self.t])
        # ┃ ③ 상대 수익 보상에는 「AI가 아무것도 안 하는」 그림자 계좌가 필요:
        # ┃   전략 계좌와 같은 날 출발하고 똑같이 현금에서 시작하며, 매일 숫자 2개를 0으로 넣음
        if canonical_reward(self.config["reward"]) == "relative_return" and not self.is_shadow:
            self.shadow = PortfolioEnv(
                self.data, {**self.config, "reward": "return"},
                start=self.start, end=self.end, scaler=self.scaler,
                features=self.features, is_shadow=True,
            )
            self.shadow.reset()
            self.shadow.t = self.shadow.episode_start = self.t   # 같은 날짜로 맞춤
        else:
            self.shadow = None
        # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        return self._get_observation(), {
            "portfolio_value": self.value,
            "safeguard_triggered": False,
        }

    # ┏━━━━━━━━━━━━━━━━━━ ✂️【삭제 · GitHub 원본】② AI 입력 ━━━━━━━━━━━━━━━━━━
    # ┃ def observation_at(self, feature_index, weights, drawdown=0.0, mdd=0.0, phase=0.0):
    # ┃     d, t = self.data, int(feature_index)
    # ┃     if not self.lookback - 1 <= t < len(d.dates):
    # ┃         raise ValueError("Not enough lookback for observation")
    # ┃     returns = d.returns[t - self.lookback + 1 : t + 1]
    # ┃     macd, macro = d.macd[t], d.macro[t]
    # ┃     if self.scaler is not None:
    # ┃         returns = self.scaler.transform("return", returns)
    # ┃         macd = self.scaler.transform("macd", macd)
    # ┃         macro = self.scaler.transform("macro", macro)
    # ┃     result = np.concatenate(
    # ┃         [
    # ┃             returns.ravel(),          # ETF별 과거 20일 수익률 (15×20 = 300개)
    # ┃             d.rsi[t] / 100,           # ETF별 RSI
    # ┃             macd,                     # ETF별 MACD
    # ┃             weights,                  # ETF별 현재 보유 비중
    # ┃             macro,                    # 거시 지표
    # ┃             *([d.risk[t]] if self.include_risk_score else []),   # 뉴스 리스크 점수
    # ┃             [drawdown, mdd, phase],   # 낙폭, 최대 낙폭, 리밸런싱 주기 위치
    # ┃         ]
    # ┃     ).astype(np.float32)
    # ┃     if not np.isfinite(result).all():
    # ┃         raise ValueError("Nonfinite observation")
    # ┃     return result
    # ┃
    # ┃ def _get_observation(self):
    # ┃     phase = rebalance_phase(self.t - self.episode_start, self.period)
    # ┃     return self.observation_at(
    # ┃         self.t - self.lag, self.weights, self.drawdown, self.mdd, phase
    # ┃     )
    # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】② AI 입력: 24차원 그룹 요약 ━━━━━━━━━━
    def observation_at(
        self, feature_index, weights, drawdown=0.0, mdd=0.0, phase=0.0, approved=None
    ):
        """파라미터 이름은 원본과 동일하게 유지 (infer.py 에서 아직 사용); mdd, phase 는 새 버전에서 사용하지 않음."""
        t = int(feature_index)
        if not TREND_HISTORY_DAYS <= t < len(self.data.dates):
            raise ValueError("Need 126 days of history for trend features")
        self.decision_t = t   # 날짜를 기억해 두고, action_weights 가 이 날의 추세 점수로 ETF를 고름
        result = self.features.state(t, np.asarray(weights, dtype=float), drawdown, approved)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite observation")
        return result

    def _get_observation(self):
        return self.observation_at(
            self.t - self.lag, self.weights, self.drawdown, approved=self.approved
        )
    # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ┏━━━━━━━━━━━━━━━━━━ ✂️【삭제 · GitHub 원본】① AI 출력 → 비중 ━━━━━━━━━━
    # ┃ def action_weights(self, action):
    # ┃     """Raw softmax weights; filter only after any ensemble averaging."""
    # ┃     action = np.asarray(action, dtype=float)
    # ┃     if action.shape != (self.n_assets,) or not np.isfinite(action).all():
    # ┃         raise ValueError("Invalid action")
    # ┃     # AI가 ETF마다 점수를 매기고, 점수가 높을수록 더 많이 배분 (softmax). 15개 모두 AI가 결정
    # ┃     logits = np.clip(action, -1, 1) * self.config.get("logit_scale", 5.0)
    # ┃     weights = np.exp(logits - logits.max())
    # ┃     return weights / weights.sum()
    # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】① 숫자 2개 → 비중 15개 ━━━━━━━━━━━━━
    def action_weights(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Invalid action: expected 2 numbers [stock, commodity]")
        if self.decision_t is None:
            raise ValueError("Call observation_at before action_weights")
        # 다이얼 2개가 바구니 3개의 금액을 정하고, 바구니 안의 종목 선택은 추세 점수 규칙이 정함
        return self.features.weights(self.decision_t, np.clip(action, -1, 1))
    # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def step(self, action):
        return self.step_weights(self.action_weights(action))

    # ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】④ 오늘이 「결정하는 날」인가 ━━━━━━━━━━━━━━━━━━
    # ┃ 실행기의 리밸런싱 사유 판단(baseline.reasons)을 AI 행동 전에 미리 계산만 해 봄 (상태 변경 없음)
    # ┃ 사유가 「hold」(조정 없음) 또는 「mdd_stop」(손절 후)이 아니면 → 오늘 AI의 새 목표가 실제로 쓰이는 날
    def decision_due(self):
        d, t = self.data, self.t
        reasons = baseline.reasons(
            d.dates[t], d.dates[t - 1] if t else None,
            self.weights, self.last_executed_weights, d.risk[t], self.mdd, self.config,
            stopped=self.safeguard_triggered,
            risk_event=self.event_state.triggers_on(d.dates[t], d.risk[t]),   # E2 미리보기 (상태 안 바꿈)
        )
        return reasons not in (["hold"], ["mdd_stop"])
    # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def step_weights(self, target, force=False, execute=True, apply_filter=True):
        """Observe at t, accrue existing holdings to t+1, then execute at t+1 close."""
        if self.done:
            raise RuntimeError("Call reset before stepping")
        original_target = np.array(target, dtype=float, copy=True)
        target = baseline.normalize_target(original_target)
        if target.shape != (self.n_assets,):
            raise ValueError("Target weights shape differs from asset universe")
        raw_target = target.copy()
        use_baseline = baseline.enabled(self.config) and apply_filter
        if apply_filter and not use_baseline:
            target = filter_target_weights(
                original_target,
                self.config.get("min_weight_threshold", MIN_WEIGHT_THRESHOLD),
                self.config.get("max_holdings"),
            )
        decision_weights = self.weights.copy()
        last_before = self.last_executed_weights.copy()
        reference = last_before if use_baseline else target
        distance = portfolio_weight_distance(decision_weights, reference)
        max_risk_score = float(self.data.risk[self.t].max())
        # ✅【추가 · 실행 규칙】E2: 오늘 위험 점수로 이벤트 발생 여부 갱신 → reasons() 에 전달
        risk_event = self.event_state.observe(self.data.dates[self.t], self.data.risk[self.t])
        reason_fn = baseline.reasons if use_baseline else get_rebalance_reasons
        reasons = reason_fn(
            self.data.dates[self.t],
            self.data.dates[self.t - 1] if self.t else None,
            self.weights,
            reference,
            self.data.risk[self.t],
            self.mdd,
            self.config,
            stopped=self.safeguard_triggered,
            **({"risk_event": risk_event["portfolio_event"]} if use_baseline else {}),
        )
        if reasons != ["mdd_stop"]:
            if not execute:
                reasons = ["hold"]  # Explicit buy-and-hold benchmark override.
            elif force:
                reasons = ([] if reasons == ["hold"] else reasons) + ["forced"]
        due = reasons not in (["hold"], ["mdd_stop"])
        if use_baseline and due:
            # Fail invalid holdings/config before advancing time or accounting.
            baseline.executable_target(raw_target, self.weights, self.config)
        decision_date = str(self.data.dates[self.t])[:10]
        start_value = self.value
        # Validate the next-close portfolio and fill before mutating episode state.
        gross = np.expm1(self.data.returns[self.t + 1])
        gross_return = float(self.weights @ gross)
        if (
            not np.isfinite(gross).all()
            or not np.isfinite(gross_return)
            or gross_return <= -1
        ):
            raise ValueError("Invalid next-close market return")
        drifted = self.weights * (1 + gross) / (1 + gross_return)
        planned = None
        if use_baseline:
            baseline.weights(drifted)
            if due and not self.safeguard_triggered:
                planned = baseline.executable_target(raw_target, drifted, self.config)
                planned_fill = baseline.execute(drifted, planned[1], self.rate)
        self.t += 1
        self.value *= 1 + gross_return
        self.weights = drifted
        previous = self.weights.copy()  # Drifted holdings immediately before execution.
        self.peak = max(self.peak, self.value)
        self.drawdown = 1 - self.value / self.peak
        self.mdd = max(self.mdd, self.drawdown)
        self.safeguard_triggered |= safeguard_breached(
            self.mdd, self.config["max_drawdown"]
        )
        turnover = cost = cost_amount = exit_turnover = exit_cost = 0.0
        desired_turnover = executed_turnover = 0.0
        executable = previous.copy()
        normal_post = previous.copy()
        entries = exits = 0
        if not self.safeguard_triggered and due:
            if use_baseline:
                target, executable, desired_turnover = planned
                turnover, cost = planned_fill
            else:
                executable = target.copy()
                desired_turnover = baseline.turnover(previous, target, self.config)
                turnover = float(np.abs(target - previous).sum())
                cost = turnover * self.rate
            cost_amount = self.value * cost
            self.value *= 1 - cost
            self.weights = executable.copy()
            normal_post = self.weights.copy()
            executed_turnover = baseline.turnover(previous, self.weights, self.config)
            entries = int(
                np.count_nonzero(
                    (previous <= baseline.EPS) & (self.weights > baseline.EPS)
                )
            )
            exits = int(
                np.count_nonzero(
                    (previous > baseline.EPS) & (self.weights <= baseline.EPS)
                )
            )
            if turnover > 0:
                self.last_executed_weights = self.weights.copy()
            # ✅【추가 · 납품판】이번에 승인된 목표를 기록해, 다음에 AI에게 「목표와 실제의 차이」를 보여 줌
            self.approved = np.asarray(target, dtype=float).copy()
            self.drawdown = 1 - self.value / self.peak
            self.mdd = max(self.mdd, self.drawdown)
            self.safeguard_triggered |= safeguard_breached(
                self.mdd, self.config["max_drawdown"]
            )
        if self.safeguard_triggered:
            reasons = (reasons + ["mdd_stop"]) if turnover > 0 else ["mdd_stop"]
            # Risk liquidation is immediate at the breach close.
            # Cancel queued buys.
            exit_turnover = float(self.weights.sum())
            exit_cost = exit_turnover * self.rate
            cost_amount += self.value * exit_cost
            self.value *= 1 - exit_cost
            executed_turnover += baseline.turnover(
                self.weights, np.zeros(self.n_assets), self.config
            )
            exits += int(np.count_nonzero(self.weights > baseline.EPS))
            self.weights = np.zeros(self.n_assets)
            self.approved = np.zeros(self.n_assets)  # ✅【추가 · 납품판】손절 후 목표를 0으로 초기화
            if exit_turnover > 0:
                self.last_executed_weights = self.weights.copy()
        final_target = self.weights.copy()
        self.drawdown = 1 - self.value / self.peak
        self.mdd = max(self.mdd, self.drawdown)
        net_return = self.value / start_value - 1
        terminated = bool(self.safeguard_triggered)
        truncated = bool(self.t >= self.end and not terminated)
        self.done = terminated or truncated
        execution_date = str(self.data.dates[self.t])[:10]
        info = {
            "last_executed_weights_before": dict(
                zip(self.data.assets, map(float, last_before))
            ),
            "last_executed_weights": dict(
                zip(self.data.assets, map(float, self.last_executed_weights))
            ),
            "pre_trade_weights": dict(zip(self.data.assets, map(float, previous))),
            "post_trade_weights": dict(zip(self.data.assets, map(float, self.weights))),
            "executable_target_weights": dict(
                zip(self.data.assets, map(float, executable))
            ),
            "normal_post_trade_weights": dict(
                zip(self.data.assets, map(float, normal_post))
            ),
            "desired_turnover": desired_turnover,
            "executed_turnover": executed_turnover,
            "normal_executed_turnover": baseline.turnover(
                previous, normal_post, self.config
            ),
            "turnover_definition": (
                "cash_inclusive_one_way_v2"
                if self.config.get("execution_policy") in (baseline.CASH_POLICY, baseline.PRIORITY_POLICY)
                else "etf_half_l1_v1"
            ),
            "transaction_cost": cost_amount,
            "holdings_count": int(np.count_nonzero(self.weights > baseline.EPS)),
            "entry_count": entries,
            "exit_count": exits,
            "rebalance_trigger": "|".join(reasons),
            "raw_target_weights": dict(zip(self.data.assets, map(float, raw_target))),
            "filtered_target_weights": dict(zip(self.data.assets, map(float, target))),
            "current_weights": dict(
                zip(self.data.assets, map(float, decision_weights))
            ),
            "portfolio_weight_distance": distance,
            "max_risk_score": max_risk_score,
            # ✅【추가 · 실행 규칙】E2 이벤트 기록
            "risk_event_policy": risk_event["policy"],
            "risk_event_triggered": bool(risk_event["portfolio_event"]),
            "risk_event_tickers": list(risk_event["event_tickers"]),
            "turnover_cap": float(self.config.get("max_rebalance_turnover", 0.15)),
            "observation_date": decision_date,
            "decision_date": decision_date,
            "execution_date": execution_date,
            "date": execution_date,
            "return_start_date": decision_date,
            "new_weights_return_start_date": execution_date,
            "new_weights_return_end_date": (
                str(self.data.dates[self.t + 1])[:10]
                if self.t + 1 < len(self.data.dates)
                else ""
            ),
            "portfolio_return": net_return,
            "gross_return": gross_return,
            "portfolio_value": self.value,
            "drawdown": self.drawdown,
            "max_drawdown": self.mdd,
            "turnover": turnover,
            "exit_turnover": exit_turnover,
            "cost": cost,
            "exit_cost": exit_cost,
            "cost_amount": cost_amount,
            "rebalanced": bool(turnover > 0 or exit_turnover > 0),
            "should_rebalance": bool(due or exit_turnover > 0),
            "rebalance_reasons": reasons,
            "rebalance_reason": "|".join(reasons),
            "cash_weight": float(np.clip(1 - self.weights.sum(), 0, 1)),
            "safeguard_triggered": terminated,
            "stop_reason": (
                "max_drawdown" if terminated else "data_end" if truncated else ""
            ),
            "reward_type": canonical_reward(self.config["reward"]),
            "run_id": self.config.get("run_id", "standalone"),
            "window_id": self.config.get("window_id", "standalone"),
        }
        for i, asset in enumerate(self.data.assets):
            a = asset.lower()
            info[f"previous_weight_{a}"] = float(previous[i])
            info[f"current_weight_{a}"] = float(self.weights[i])
            info[f"target_weight_{a}"] = float(final_target[i])
            info[f"model_target_weight_{a}"] = float(raw_target[i])
            info[f"raw_target_weight_{a}"] = float(raw_target[i])
            info[f"filtered_target_weight_{a}"] = float(target[i])
            info[f"decision_current_weight_{a}"] = float(decision_weights[i])
            info[f"weight_change_{a}"] = float(self.weights[i] - previous[i])
            info[f"weight_{a}"] = float(final_target[i])
            info[f"held_{a}"] = float(self.weights[i])
        self.history.append(info.copy())
        # ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】③ 상대 수익 보상 ━━━━━━━━━━━━━━━━━━
        # ┃ 그림자 계좌(AI가 아무것도 안 함)도 같은 날 한 걸음 전진: 숫자 2개를 0으로 목표를 계산해 같은 실행기에 넘김
        if self.shadow is not None:
            zero_return = 0.0
            if not self.shadow.done:
                self.shadow.decision_t = self.shadow.t
                _, _, _, _, zero_info = self.shadow.step_weights(
                    self.shadow.action_weights(ZERO_ACTION)
                )
                zero_return = zero_info["portfolio_return"]
            # ┃ 보상 = 100 × (전략 계좌의 오늘 로그 수익률 − 그림자 계좌의 오늘 로그 수익률)
            reward = relative_log_reward(net_return, zero_return)
            info["zero_action_return"] = self.history[-1]["zero_action_return"] = zero_return
            self.history[-1]["reward"] = info["reward"] = reward
            return self._get_observation(), reward, terminated, truncated, info
        # ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 아래는 원본 보상 (reward 가 relative_return 이 아닐 때 계속 사용 가능, 예: 그림자 계좌 자신)
        reward = calculate_reward(
            self.config["reward"],
            net_return,
            drawdown=self.drawdown,
            mdd=self.mdd,
            history=self.history,
            window=self.config.get("reward_window", 20),
            mdd_lambda=self.config.get("mdd_lambda", 0.1),
            annual_rf=self.config.get("risk_free_annual", 0.0),
            executed_turnover=executed_turnover,
            turnover_penalty_lambda=(
                self.config.get("turnover_penalty_lambda", 0.003)
                if use_baseline
                else 0.0
            ),
        )
        self.history[-1]["reward"] = info["reward"] = reward
        return self._get_observation(), reward, terminated, truncated, info


# ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】④ 학습 1스텝 = 결정 1회 ━━━━━━━━━━━━━━━━━━━━━━
# ┃ GitHub 원본: 학습 1스텝 = 1거래일 (AI가 매일 답하지만, 리밸런싱 날이 아니면 그 답은 버려짐)
# ┃ 납품판: AI는 「결정하는 날」에만 답하고, 그 사이 날들은 자동으로 넘어감
# ┃   → 사이 날들의 보상은 모두 더해서 그 결정의 보상으로 줌 (매일의 수익·비용 계산은 그대로)
class DecisionStepEnv(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        # 결정하지 않는 날 넘겨줄 임시 목표 (그날은 실행기가 매매하지 않으므로 값은 결과에 영향 없음)
        self.hold_target = np.full(env.n_assets, 1.0 / env.n_assets)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # 첫 「결정하는 날」까지 앞으로 감기
        while not self.env.decision_due():
            obs, _, terminated, truncated, _ = self.env.step_weights(self.hold_target)
            if terminated or truncated:
                raise ValueError("Training episode has no actionable close")
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)   # 결정하는 날: AI 답 사용
        daily = [info]
        # 다음 「결정하는 날」까지 하루씩 진행, 보상은 누적
        while not (terminated or truncated) and not self.env.decision_due():
            obs, daily_reward, terminated, truncated, row = self.env.step_weights(self.hold_target)
            reward += daily_reward
            daily.append(row)
        return obs, reward, terminated, truncated, {**info, "daily_history": daily}
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
