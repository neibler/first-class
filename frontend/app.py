"""First Class UI shell: brand, four-item menu, the selected page, API readiness."""

import streamlit as st

from frontend.ui import PAGE_INFO, back_link, brand, health_panel, navigation, styles
from frontend.ui import ASSETS, DETAILS, sync_theme, text_size_toggle

st.set_page_config(
    page_title="FIRST CLASS · 퍼스트 클래스",
    page_icon=":material/flight:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

pages = [
    st.Page(
        f"app_pages/{slug}.py",
        title=title,
        icon=f":material/{icon}:",
        url_path=slug,
        default=slug == "portfolio",
    )
    for slug, title, icon in PAGE_INFO
]
page = st.navigation(pages, position="hidden")
slug = page.url_path or "portfolio"
# Registered in the app's own runtime (AppTest creates separate runtimes).
theme_watcher = st.components.v2.component(
    "theme_sync",
    html="<span></span>",
    js=(ASSETS / "theme_sync.js").read_text(encoding="utf-8"),
)
with st.container(key="fc-theme-sync", height=1, border=False):
    sync_theme(theme_watcher)
styles(slug)

rail, content = st.columns([1, 4.6], gap="medium")
with rail:
    with st.container(key="fc-rail"):
        brand()
        navigation()
        text_size_toggle()
with content:
    if slug in DETAILS:
        back_link(slug)
    page.run()
    with st.container(key="fc-footer"):
        # Spec (docs/reference, ethics): every output carries this disclaimer —
        # education only, not investment advice, past results not guaranteed.
        st.caption(
            "교육용 데모 · 투자 조언이 아니며, 과거 성과가 미래 수익을 보장하지 않아요."
        )
    health_panel(slug)
