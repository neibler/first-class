"""ETF analysis for beginners: three plain answers, each with a detail page."""

import streamlit as st

from frontend.api_client import APIError
from frontend.charts import asset_return
from frontend.correlation_client import load_correlations
from frontend.etf_choice import WINDOWS, choose_asset, choose_window
from frontend.insights_client import load_asset_history
from frontend.relations_text import (
    apart_groups,
    conclusion,
    etf_label,
    partners,
    top_partners,
)
from frontend.shap_client import load_model_shap
from frontend.shap_explanations import group_shap_features
from frontend.shap_presentation import select_factors
from frontend.ui import card, detail_link, empty_state, page_heading

DIRECTIONS = {"increase": "▲ 비중을 높이는 쪽", "decrease": "▼ 비중을 낮추는 쪽"}

page_heading(
    "ETF 분석",
    "ETF ANALYSIS / 02",
    "궁금한 ETF를 골라 보세요. AI가 왜 이만큼 담았는지, 요즘 가격은 어땠는지 알려 드려요.",
)
ticker = choose_asset("correlation", where=st.columns(2)[0])

with card("factors"):
    st.subheader("AI는 왜 이 비중을 정했나요?")
    try:
        shap = load_model_shap(None)
    except APIError as exc:
        st.warning(str(exc))
        shap = None
    if shap and ticker not in shap["assets"]:
        empty_state(
            f"{ticker}의 AI 판단 기록이 없습니다. "
            "AI가 이 ETF를 담지 않았거나 판단 기록이 저장되지 않은 경우예요.",
            icon="hourglass_empty",
            link=("app_pages/shap.py", "판단 기록이 있는 ETF 보기", "hub"),
        )
    elif shap:
        row = shap["assets"][ticker]["decisions"][-1]
        # The period selector below does not apply here: SHAP is stored per
        # monthly decision, so this card always shows the latest one.
        st.caption(
            f"{row['date']} 결정 기준 (가장 최근) · AI 판단 기록은 평가 기간 중 일부 결정일만 저장됩니다."
        )
        st.markdown(
            f"AI가 계산한 {ticker} 목표 비중은 **{row['final_value']:.0%}** 입니다."
        )
        if not any(row["shap_values"]):
            # Every contribution is 0 for this decision only: relative to the
            # reference input no signal moved the weight. That says nothing about
            # other inputs, so do not claim the weight never changes.
            st.info(
                f"이 결정에서는 기준 비중과 비교해 {ticker} 비중"
                f"({row['final_value']:.0%})을 움직인 신호가 없습니다."
            )
        else:
            factors = group_shap_features(
                shap["features"], row["shap_values"], ticker, row
            )
            selected, _ = select_factors(factors, "unknown")
            st.caption("비중을 가장 크게 움직인 신호 3개입니다.")
            for factor in selected:
                st.markdown(
                    f"**{factor['label']}** · "
                    f"{DIRECTIONS.get(factor['direction'], '영향 없음')}"
                )
        st.caption(
            "자세히 보기에서는 결정일을 바꿔 저장된 "
            f"{len(shap['assets'][ticker]['decisions'])}개 결정일의 판단도 볼 수 있습니다. "
            "AI 판단에 대한 설명이며 투자 권유가 아닙니다."
        )
    detail_link("shap", "AI 판단 근거 자세히 보기 · 지난 결정일도 보기")

# Applies to the two market cards below only, so it sits right above them.
window = choose_window(
    "correlation",
    "가격·관계 분석 기간",
    where=st.columns(2)[0],
)
st.caption("아래 두 카드는 실제 시장 가격 데이터 기준입니다.")

with card("asset-history"):
    st.subheader("가격은 어떻게 움직였나요?")
    try:
        history = load_asset_history(ticker, window)
    except APIError as exc:
        st.warning(str(exc))
        history = None
    if history:
        rows = history["rows"]
        change = rows[-1]["cumulative_return"]
        st.markdown(
            f"최근 {WINDOWS[window]}({rows[0]['date']} ~ {rows[-1]['date']}) 동안 "
            f"{ticker} 가격이 **{abs(change):.1%} "
            f"{'올랐' if change >= 0 else '내렸'}습니다.**"
        )
        st.altair_chart(asset_return(rows), width="stretch")
    detail_link("price", "가격·지표(RSI·MACD) 자세히 보기")

with card("relations"):
    st.subheader("다른 자산과 같이 움직이나요?")
    try:
        data = load_correlations(ticker, window)
    except APIError as exc:
        st.warning(str(exc))
        data = None
    together, opposite = partners(data["all_relationships"]) if data else (None, None)
    if together:
        # Beginners: one conclusion and two names each side (most together /
        # most apart first); numbers live on the expert page.
        st.markdown(conclusion(ticker, together, opposite))
        same, apart = top_partners(data["all_relationships"], count=2)
        left, right = st.columns(2)
        with left:
            st.markdown("**같이 움직여요**")
            for row in same:
                st.markdown(f"{etf_label(row['name'])} · {row['strength']}")
            if not same:
                st.caption("뚜렷하게 같이 움직이는 ETF가 없어요.")
        with right:
            # Each row under its own direction: one negative row must not
            # label a positive one as "반대로".
            for title, rows in apart_groups(apart):
                st.markdown(f"**{title}**")
                for row in rows:
                    st.markdown(f"{etf_label(row['name'])} · {row['strength']}")
        st.caption(f"최근 {WINDOWS[window]} 실제 가격 기준 · 다른 ETF와 비교")
    elif data:
        st.info(data["message"] or "비교할 ETF 관계가 없습니다.")
    detail_link("relations", "전문가용 자세히 보기 · 관계 지도와 내 포트폴리오")
