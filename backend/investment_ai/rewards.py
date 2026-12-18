from .accounting import sharpe_ratio
import numpy as np


# ┏━━━━━━━━━━━━━━━━━━ ✅【추가 · 납품판】③ 상대 수익 보상 ━━━━━━━━━━━━━━━━━━━━━━
# ┃ 납품 패키지에는 이 원본 코드가 없어, 납품 보고서의 설명에 따라 다시 작성함:
# ┃   「학습 보상 = 전략 계좌와 같은 실행 규칙의 제로 액션 계좌 간 비용 차감 로그 수익률 차이」
# ┃   「정식 보상은 두 값의 차이에 100을 곱한 것」
# ┃ strategy_return：전략 계좌의 당일 비용 차감 후 수익률
# ┃ zero_return    ：그림자 계좌(AI의 두 숫자를 모두 0으로 둔 계좌)의 같은 날 비용 차감 후 수익률
def relative_log_reward(strategy_return, zero_return, scale=100.0):
    return float(scale * (np.log1p(strategy_return) - np.log1p(zero_return)))
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━



def canonical_reward(name):
    return {"portfolio_return": "return", "rolling_sharpe": "sharpe"}.get(name, name)


def calculate_reward(
    name,
    portfolio_return,
    *,
    drawdown,
    history,
    window=20,
    mdd_lambda=0.1,
    annual_rf=0.0,
    mdd=None,
    executed_turnover=0.0,
    turnover_penalty_lambda=0.0,
):
    penalty = turnover_penalty_lambda * executed_turnover
    name = canonical_reward(name)
    if name == "return":
        return float(portfolio_return - penalty)
    if name == "return_mdd":
        cumulative = mdd if mdd is not None else max(row["drawdown"] for row in history)
        return float(portfolio_return - mdd_lambda * cumulative - penalty)
    if name == "return_mdd_incremental":
        current_mdd = float(mdd if mdd is not None else max(row["drawdown"] for row in history))
        previous_mdd = float(history[-2].get("max_drawdown", 0.0)) if len(history) > 1 else 0.0
        new_mdd = max(0.0, current_mdd - previous_mdd)
        return float(portfolio_return - mdd_lambda * new_mdd - penalty)
    if name == "sharpe":
        value = sharpe_ratio(
            [row["portfolio_return"] for row in history[-window:]],
            annual_rf,
            minimum=window,
        )
        return (0.0 if value is None else value) - penalty
    raise ValueError(f"Unsupported reward: {name}")
