"""One place for the plain meaning of every finance term on the dashboard.

`term("MDD")` returns the word with a dotted underline; hovering shows the meaning.
Use it inside st.markdown / st.caption with unsafe_allow_html=True. All text
here is fixed, so nothing user-supplied reaches the HTML.
"""

from html import escape

# Each meaning is three short lines: what it is, which way is good, an example.
# The browser shows the line breaks in the hover box.
TERMS = {
    "누적 수익률": (
        "처음 넣은 돈이 지금까지 몇 % 늘거나 줄었는지예요.\n"
        "높을수록 좋아요.\n"
        "예: 100만 원이 110만 원이 되면 +10%예요."
    ),
    "MDD": (
        "최대 하락폭. 가장 많았던 때보다 가장 많이 줄어든 폭이에요.\n"
        "0%에 가까울수록 좋아요.\n"
        "예: 110만 원까지 갔다가 99만 원이 되면 −10%예요."
    ),
    "최대 하락폭": (
        "가장 많았던 때보다 가장 많이 줄어든 폭이에요.\n"
        "0%에 가까울수록 좋아요.\n"
        "예: 110만 원까지 갔다가 99만 원이 되면 −10%예요."
    ),
    "하락폭": (
        "그날, 그때까지 가장 많았던 때보다 줄어 있는 폭이에요.\n"
        "0%면 그날이 최고 기록이라 좋아요.\n"
        "예: 최고 110만 원, 그날 104.5만 원이면 −5%예요."
    ),
    "현재 낙폭": (
        "마지막 날, 가장 많았던 때보다 줄어 있는 폭이에요.\n"
        "0%면 최고 기록 그대로라 좋아요.\n"
        "예: 최고 110만 원, 지금 99만 원이면 −10%예요."
    ),
    "변동성": (
        "수익률이 1년 동안 얼마나 크게 오르내렸는지예요.\n"
        "낮을수록 덜 출렁여요.\n"
        "예: 20%면 1년에 보통 ±20% 안팎으로 오르내렸다는 뜻이에요."
    ),
    "Sharpe": (
        "같은 위험을 지고 수익을 얼마나 냈는지예요.\n"
        "높을수록 좋아요.\n"
        "예: 수익이 같다면 덜 출렁인 쪽의 값이 더 높아요."
    ),
    "VaR": (
        "평소 나쁜 날(20일 중 하루 정도) 하루에 잃은 정도예요.\n"
        "작을수록 좋아요.\n"
        "예: −2%면 1,000만 원에서 하루 약 20만 원이에요."
    ),
    "CVaR": (
        "VaR보다 더 나쁜 날들에 평균 잃은 정도예요.\n"
        "작을수록 좋아요.\n"
        "예: −3%면 1,000만 원에서 하루 평균 약 30만 원이에요."
    ),
    "RSI": (
        "최근 오른 힘과 내린 힘을 0~100으로 나타낸 값이에요.\n"
        "70 이상은 많이 오른 상태, 30 이하는 많이 내린 상태예요.\n"
        "예: 75면 짧은 기간에 많이 오른 편이에요."
    ),
    "MACD": (
        "최근 가격 흐름과 조금 더 긴 흐름의 차이예요.\n"
        "0보다 크면 최근 흐름이 더 강해요.\n"
        "예: 0 아래에서 위로 올라서면 오르는 힘이 붙는 중이에요."
    ),
    "상관계수": (
        "두 자산이 얼마나 같이 움직였는지를 −1~+1로 나타낸 값이에요.\n"
        "섞어 담을 때는 낮을수록 좋아요.\n"
        "예: +0.9면 거의 같이, −0.5면 꽤 반대로 움직였어요."
    ),
    "리밸런싱": (
        "정해 둔 비중에서 벗어난 자산을 사고팔아 다시 맞추는 일이에요.\n"
        "정한 위험 수준을 지키는 데 도움이 돼요.\n"
        "예: 60%로 정한 주식이 70%가 되면 10%p를 팔아 60%로 맞춰요."
    ),
    "비중을 조정한 날": (
        "AI가 실제로 사고팔아 비중을 바꾼 날의 수예요.\n"
        "너무 많으면 거래 비용이 커져요.\n"
        "예: 1년에 12일이면 대략 한 달에 한 번이에요."
    ),
    "하루 평균 거래 비중": (
        "비중을 조정한 날, 포트폴리오의 몇 %를 사고팔았는지예요.\n"
        "낮을수록 비용이 적게 들어요.\n"
        "예: 100%면 판 금액과 산 금액을 합쳐 전체만큼 거래한 셈이에요."
    ),
    "평균 관계": (
        "지금 담은 ETF끼리 상관계수를 비중으로 평균한 값이에요.\n"
        "낮을수록 잘 섞여 한꺼번에 떨어질 위험이 줄어요.\n"
        "예: +0.2면 서로 대체로 따로 움직였어요."
    ),
    "기준 비중": (
        "학습 기간 입력값의 평균을 넣었을 때 AI가 주는 비중이에요.\n"
        "좋고 나쁨이 아니라 설명의 출발점이에요.\n"
        "예: 기준 15%에 신호 효과 +3%p면 목표 비중은 18%예요."
    ),
    "거래 비용": (
        "사고팔며 낸 수수료·슬리피지 가정 비용을 처음 투자금 대비로 본 값이에요.\n"
        "낮을수록 좋아요.\n"
        "예: 0.5%면 1,000만 원에서 약 5만 원이에요."
    ),
}


def term(word, label=None):
    """`word` with a dotted underline; its meaning opens on hover, Tab focus or
    tap (tabindex makes it focusable). A `title` tooltip would reach mouse
    users only, so the meaning is a real element that CSS shows (.fc-tip)."""
    meaning = TERMS[word]
    return (
        f'<span class="fc-term" tabindex="0">{escape(label or word)}'
        f'<span class="fc-tip" role="tooltip">{escape(meaning)}</span></span>'
    )
