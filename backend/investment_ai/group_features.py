"""
████████████████████████████████████████████████████████████████████████
██  【신규 파일 · 납품판에서 가져옴】그룹 분류 + 추세 점수 + 「숫자 2개 → 비중 15개」
██
██  출처: 납품 패키지 backend/investment_ai/formal_features.py (로직 그대로 이식)
██  GitHub 원본에는 이 파일이 없음.
██  역할:
██    ① weights()：AI는 숫자 2개만 주고, 여기서 고정 규칙으로 ETF 15개의 비중을 계산
██    ② state()  ：AI에게 보여 주는 24차원 입력 (납품판의 「계기판」)
████████████████████████████████████████████████████████████████████████
"""

import numpy as np
import pandas as pd

# ── ETF 15개를 바구니 3개로 나눔 (고정값, 납품판과 동일) ──────────────────────
GROUPS = (
    ("SPY", "QQQ", "SMH", "SCHD", "XLE", "EFA", "VNQ"),  # 주식 바구니
    ("SHY", "IEF", "TLT", "TIP", "LQD"),                  # 채권 바구니
    ("GLD", "DBB", "DBA"),                                # 원자재 바구니
)
SIZES = (3, 2, 2)                       # 바구니별 최대 선택 종목 수
BASE_BUDGET = (0.55, 0.25, 0.20)        # 기본 배분: 주식 55%, 채권 25%, 원자재 20%
TREND_HISTORY_DAYS = 126                # 추세 점수는 최대 126일을 보므로 그 이전 날짜는 계산 불가
ZERO_ACTION = np.zeros(2, dtype=np.float32)  # 두 숫자가 모두 0 = 「AI가 아무것도 하지 않음」

# 24차원 입력의 이름 (순서는 납품판 model_manifest.json 과 완전히 동일)
STATE_NAMES = [
    "stock_trend_21", "stock_trend_63", "stock_trend_126",
    "bond_trend_21", "bond_trend_63", "bond_trend_126",
    "commodity_trend_21", "commodity_trend_63", "commodity_trend_126",
    "stock_vol_x50", "bond_vol_x50", "commodity_vol_x50",
    "stock_risk_max", "bond_risk_max", "commodity_risk_max",
    "stock_weight", "bond_weight", "commodity_weight",
    "drawdown_x5", "cash",
    "stock_approved_gap", "bond_approved_gap", "commodity_approved_gap",
    "gap_half_l1",
]


class GroupFeatures:
    def __init__(self, data):
        assets = list(data.assets)
        # 각 바구니에 속한 ETF가 15개 중 몇 번째인지 (인덱스)
        self.groups = [np.array([assets.index(a) for a in group]) for group in GROUPS]

        # ── 추세 점수: 「최근에 얼마나 안정적으로 올랐는가」──────────────────────
        returns = pd.DataFrame(data.returns)                      # 일별 등락률
        vol = returns.rolling(63).std().clip(lower=0.003)         # 최근 63일 변동성 크기
        self.trend = np.stack(
            [
                # 과거 h일 누적 상승률 ÷ 변동성, −3 ~ +3 범위로 제한
                (returns.rolling(h).sum() / (vol * np.sqrt(h))).clip(-3, 3).to_numpy()
                for h in (21, 63, 126)                             # 1개월, 3개월, 6개월
            ],
            axis=-1,
        )
        self.vol = vol.to_numpy()
        self.risk = data.risk                                      # 뉴스 리스크 점수
        # 각 바구니의 평균 추세 (AI에게 보여 주는 「시장 상황」)
        self.market = np.stack(
            [self.trend[:, g, :].mean(axis=1) for g in self.groups], axis=1
        )

    # ── ② AI에게 보여 주는 24차원 입력 ───────────────────────────────────────
    def state(self, t, weights, drawdown, approved):
        """t=오늘; weights=현재 실제 보유 비중; approved=지난번 승인된 목표 (없으면 None)."""
        gap = np.zeros_like(weights) if approved is None else approved - weights
        parts = [
            self.market[t].ravel(),                                # 9개: 바구니 3개 × 기간 3개의 추세
            [self.vol[t, g].mean() * 50 for g in self.groups],     # 3개: 바구니별 변동성
            [self.risk[t, g].max() for g in self.groups],          # 3개: 바구니별 최고 뉴스 리스크 점수
            [weights[g].sum() for g in self.groups],               # 3개: 바구니별 현재 비중
            [drawdown * 5, 1 - weights.sum()],                     # 2개: 낙폭, 현금 비중
            [gap[g].sum() for g in self.groups],                   # 3개: 승인 목표와 실제 보유의 차이
            [np.abs(gap).sum() / 2],                               # 1개: 전체 차이
        ]
        return np.concatenate(parts).astype(np.float32)

    # ── ① AI의 숫자 2개 → ETF 15개의 비중 ────────────────────────────────
    def weights(self, t, action):
        score = self.trend[t].mean(axis=1)          # 각 ETF의 추세 점수 (3개 기간 평균)
        equity, real = action[:2]                    # AI의 숫자 2개: 주식 다이얼, 원자재 다이얼
        # 기본 55/25/20 에 각각 e^(AI의 숫자)를 곱함; 채권은 항상 e^0 = 1
        sleeves = np.array(BASE_BUDGET) * np.exp([equity, 0, real])
        sleeves /= sleeves.sum()                     # 다시 합계 100%로 맞춤
        target = np.zeros(len(score))
        for g, count, budget in zip(self.groups, SIZES, sleeves):
            best = g[np.argsort(-score[g], kind="stable")[:count]]  # 바구니 안에서 추세 점수 상위 종목
            tilt = np.exp(0.32 * score[best])                       # 점수가 높을수록 조금 더 배분
            target[best] = budget * tilt / tilt.sum()
        return target                                # 비중 15개 (선택되지 않은 종목은 0)
