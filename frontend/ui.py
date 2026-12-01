"""Shared light theme, four-item navigation, detail links and API readiness."""

from pathlib import Path

import streamlit as st

from frontend import api_client

ASSETS = Path(__file__).parent / "assets"

# Pages shown in the left menu, in order.
MENU = [
    ("portfolio", "포트폴리오", "flight_takeoff"),
    ("correlation", "ETF 분석", "query_stats"),
    ("report", "운용 리포트", "assessment"),
    ("research", "AI 도우미", "smart_toy"),
]
# Verification and evidence pages opened by a button, with the menu they belong to.
DETAILS = {
    "performance": ("전략 성과 비교", "trending_up", "report"),
    "shap": ("AI 판단 근거", "hub", "correlation"),
    "price": ("가격·지표 상세", "show_chart", "correlation"),
    "relations": ("자산 관계 상세", "share", "correlation"),
    "anova": ("ANOVA 통계 검증", "analytics", "report"),
    "trades": ("사고판 내역", "swap_horiz", "report"),
    "risk": ("위험 지표 상세", "shield", "report"),
}
PAGE_INFO = MENU + [(slug, title, icon) for slug, (title, icon, _) in DETAILS.items()]
HEALTH_NOTES = {
    "portfolio": "포트폴리오 화면은 저장 모델의 백테스트 API를 사용합니다.",
    "performance": (
        "이 화면은 활성 투자 모델의 백테스트 API를 사용합니다. "
        "모델이 로드되지 않으면 성과를 표시할 수 없습니다."
    ),
    "shap": "이 화면은 활성 투자 모델에 저장된 SHAP 결과를 조회합니다.",
    "price": "이 화면은 모델 학습 입력의 가격·RSI·MACD(/assets/{ticker}/history)를 사용합니다.",
    "relations": "이 화면은 서버의 시장 데이터로 계산한 자산 관계 분석 결과를 사용합니다.",
    "correlation": (
        "ETF 분석의 AI 판단 신호는 저장된 SHAP 결과를, 가격·지표 흐름은 모델 학습 입력을, "
        "자산 관계는 서버의 시장 데이터로 계산한 결과를 사용합니다."
    ),
    "report": "운용 리포트는 활성 투자 모델의 백테스트·리밸런싱 이력 API를 사용합니다.",
    "trades": "이 화면은 리밸런싱 이력 API와 참고용 목표 비중 추론 API를 사용합니다.",
    "risk": "이 화면은 백테스트 API와 위험 지표(/risk) API를 사용합니다.",
    "research": (
        "/health는 서버 연결 상태입니다. 리서치에 필요한 키·뉴스 DB·임베딩 모델의 "
        "준비 여부는 분석 요청에서 확인하며, model_loaded는 리서치 준비 상태가 아닙니다."
    ),
    "anova": (
        "이 화면은 저장된 통계 결과를 조회합니다. /health의 투자 모델 상태와 "
        "SHAP 준비 여부는 통계 결과 조회 가능 여부와 별개입니다."
    ),
}


def menu_of(slug):
    """The left-menu item a page belongs to (detail pages highlight their parent)."""
    return DETAILS[slug][2] if slug in DETAILS else slug


# Each menu has its own accent, so the user always knows where they are. These are
# chrome colors only; up/down data colors are --fc-up (red) / --fc-down (blue).
MENU_ACCENTS = {
    "portfolio": "#2b8fd6",
    "correlation": "#14a394",
    "report": "#4a55c8",
    "research": "#8a5cf0",
}
# Always shipped: theme_sync.js sets data-fc-theme on <html> in the browser, so the
# dark colors apply the moment the theme changes, even without a rerun.
DARK_TOKENS = """
:root[data-fc-theme="dark"] {
  --fc-ink: #e4ebf5;
  --fc-muted: #9aabc0;
  --fc-line: #2b3a52;
  --fc-card: #182131;
  --fc-hover: #22304a;
  --fc-up: #ff6b6f;
  --fc-down: #6d9bff;
  --fc-up-soft: #3a1f26;
  --fc-down-soft: #1b2a47;
  --fc-skeleton: #22304a;
  --fc-shadow: rgba(0, 0, 0, 0.25);
}
"""
# "Big text" toggle: larger type only. Zooming the whole page blurred charts
# (drawn as bitmaps), so text grows here and charts draw larger labels instead.
BIG_TEXT = """
.stMainBlockContainer [data-testid="stMarkdownContainer"] p,
.stMainBlockContainer [data-testid="stMarkdownContainer"] li,
.stMainBlockContainer [data-testid="stCaptionContainer"],
.stMainBlockContainer [data-testid="stWidgetLabel"] p,
.stMainBlockContainer [data-testid="stMetricLabel"] p,
.stMainBlockContainer .fc-metric-label,
.stMainBlockContainer [data-testid="stAlertContentInfo"] p {
  font-size: 1.14rem;
  line-height: 1.6;
}
.stMainBlockContainer [data-testid="stMetricValue"] { font-size: 1.85rem; }
.stMainBlockContainer h1 { font-size: 2.05rem; }
.stMainBlockContainer h3 { font-size: 1.3rem; }
.fc-hero-number { font-size: 3rem; }
/* The left menu is narrow: keep it at its normal size so labels do not wrap. */
.st-key-fc-rail [data-testid="stMarkdownContainer"] p,
.st-key-fc-rail [data-testid="stCaptionContainer"],
.st-key-fc-rail [data-testid="stWidgetLabel"] p {
  font-size: 14px;
  line-height: 1.4;
}
"""


def big_text():
    return bool(st.session_state.get("big_text"))


def dark_mode():
    """Whether Streamlit is showing its dark theme (system or settings menu).

    The browser's report (theme_sync) wins: a switch in the settings menu does
    not rerun the app, so st.context alone can stay on the old theme.
    """
    reported = st.session_state.get("fc_theme_mode")
    if reported in ("dark", "light"):
        return reported == "dark"
    try:
        return st.context.theme.type == "dark"
    except AttributeError:
        return False


def sync_theme(component):
    """Mount the invisible theme watcher and remember what the browser shows."""
    current = "dark" if dark_mode() else "light"
    result = component(
        data={"mode": current},
        key="fc_theme_sync",
        default={"mode": current},
        on_mode_change=lambda: None,
    )
    mode = getattr(result, "mode", None)
    if mode in ("dark", "light"):
        st.session_state["fc_theme_mode"] = mode


def up_color():
    return "#ff6b6f" if dark_mode() else "#e0383e"


def down_color():
    return "#6d9bff" if dark_mode() else "#2f6fed"


def styles(slug):
    menu = menu_of(slug)
    css = (
        (ASSETS / "theme.css")
        .read_text(encoding="utf-8")
        .replace("__CURRENT_PAGE__", menu)
        .replace("__ACCENT__", MENU_ACCENTS.get(menu, "#2f6fed"))
        .replace("__DARK_TOKENS__", DARK_TOKENS)
        .replace("__BIG_TEXT__", BIG_TEXT if big_text() else "")
    )
    st.html("<style>" + css + "</style>")


def text_size_toggle():
    """Left-rail switch for larger text; remembered for the session. No ? help:
    the label says what it does."""
    st.toggle("글씨 크게", key="big_text")


def animation(name):
    """CCv2 component from assets/<name>.js (root element `.<name>-root`).

    Registered on every run, like the flight path: AppTest creates separate
    runtimes and each needs its own registration. Animations can be replayed
    and show the final state at once when the OS asks for reduced motion.
    """
    return st.components.v2.component(
        name,
        html=f'<div class="{name}-root"></div>',
        js=(ASSETS / f"{name}.js").read_text(encoding="utf-8"),
    )


def hero_number(label, value, compare=None, period=None):
    """One big result number, tinted red (이익) or blue (손실) by its sign.

    `period` (e.g. "2025-05-28 ~ 2026-09-30") sits next to the label as a chip.
    The number counts up from 0% whenever the page shows it; a click replays it.
    """
    from html import escape

    side = "up" if value >= 0 else "down"
    chip = f'<span class="fc-hero-period">{escape(period)}</span>' if period else ""
    with st.container(key=f"card-hero-{side}"):
        st.html(f'<div class="fc-hero-label">{escape(label)}{chip}</div>')
        animation("count_up")(
            data={"value": value, "big": big_text()},
            key="hero_count_up",
            height="content",
        )
        if compare:
            st.caption(compare)


def term_metric(where, label, word, value, **kwargs):
    """st.metric whose label is a glossary term (dotted underline, meaning on
    hover) instead of a separate ? icon. The metric keeps its own label for
    screen readers and tests; only the visible label is replaced."""
    from frontend.glossary import term

    where.html(f'<div class="fc-metric-label">{term(word, label)}</div>')
    where.metric(label, value, label_visibility="collapsed", **kwargs)


def skeleton(rows=2, height=140):
    """Grey placeholder boxes while an API answer loads; call .empty() after."""
    holder = st.empty()
    holder.html(
        "".join(
            f'<div class="fc-skeleton" style="height:{height}px"></div>'
            for _ in range(rows)
        )
    )
    return holder


def empty_state(message, icon="info", link=None):
    """A friendly 'nothing here yet' note with an icon and an optional next step.

    `link` is (page path, label, icon name) for the button that helps next.
    """
    st.info(message, icon=f":material/{icon}:")
    if link:
        page, label, link_icon = link
        st.page_link(page, label=label, icon=f":material/{link_icon}:")


def brand():
    with st.container(key="fc-brand", gap=None):
        st.markdown(":material/flight: **FIRST CLASS**")
        st.caption("퍼스트 클래스")


def navigation():
    with st.container(key="fc-nav", gap="small"):
        for slug, title, icon in MENU:
            with st.container(key=f"nav-{slug}"):
                st.page_link(
                    f"app_pages/{slug}.py",
                    label=title,
                    icon=f":material/{icon}:",
                    width="stretch",
                )


def page_heading(title, eyebrow, description):
    with st.container(key="page-heading"):
        st.caption(eyebrow)
        st.title(title)
        if description:
            st.caption(description)


def keep_choice(widget_key, memory_key):
    """Restore a selectbox after visiting another page.

    Streamlit drops a widget's state once a run does not draw it, so the choice
    is also kept under a plain key that every page reads and writes.
    """
    if widget_key not in st.session_state and memory_key in st.session_state:
        st.session_state[widget_key] = st.session_state[memory_key]


def card(name):
    """A white rounded card; `name` must be unique on the page."""
    return st.container(key=f"card-{name}")


def detail_link(slug, label=None):
    """Button-like link that opens a verification or evidence page."""
    title, icon, _ = DETAILS[slug]
    with st.container(key=f"detail-{slug}"):
        st.page_link(
            f"app_pages/{slug}.py",
            label=label or f"{title} 보기",
            icon=f":material/{icon}:",
        )


def back_link(slug):
    """Return from a detail page to the menu page it belongs to."""
    parent = menu_of(slug)
    title = next(name for key, name, _ in MENU if key == parent)
    with st.container(key=f"back-{slug}"):
        st.page_link(
            f"app_pages/{parent}.py",
            label=f"{title} 화면으로 돌아가기",
            icon=":material/arrow_back:",
        )


@st.fragment
def health_panel(slug):
    with st.expander("API 준비 상태"):
        st.button("연결 상태 새로고침", key="refresh_health")
        try:
            health = api_client.get_health()
        except api_client.APIError as exc:
            st.error(str(exc))
        else:
            st.success("API 연결 정상")
            if health.model_loaded:
                st.info("모델 로드됨")
            else:
                st.warning("모델이 로드되지 않았습니다.")
        st.caption(HEALTH_NOTES.get(slug, "/health 실시간 조회"))
