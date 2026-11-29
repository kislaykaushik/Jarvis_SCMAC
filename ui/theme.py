"""Shared look & feel: CSS that works in both Streamlit light and dark themes, plus small HTML components.
Colours use the indigo accent or semi-transparent fills so they adapt to either background."""
import html
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ASSETS = Path(__file__).resolve().parents[1] / "assets"

ACCENT = "#6366F1"

CSS = """
<style>
.block-container {padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1320px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.nbp-hero {margin-bottom: 1.2rem;}
.nbp-hero .eyebrow {font-size: .74rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: #6366F1;}
.nbp-hero h1 {font-size: 2rem; font-weight: 750; margin: .15rem 0 .2rem 0; padding: 0;}
.nbp-hero p {opacity: .66; margin: 0; font-size: .98rem;}

.kpi {border: 1px solid rgba(128,128,128,.20); border-radius: 14px; padding: 14px 16px 12px;
      background: linear-gradient(180deg, rgba(99,102,241,.07), rgba(99,102,241,.015)); height: 100%;}
.kpi .label {font-size: .72rem; opacity: .62; text-transform: uppercase; letter-spacing: .06em; font-weight: 600;}
.kpi .value {font-size: 1.55rem; font-weight: 720; margin-top: 2px; line-height: 1.25;}
.kpi .hint {font-size: .78rem; opacity: .6; margin-top: 2px;}

.pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .74rem; font-weight: 600;
       background: rgba(99,102,241,.13); color: #6366F1; margin: 0 6px 6px 0; white-space: nowrap;}
.pill.green {background: rgba(16,185,129,.14); color: #10B981;}
.pill.amber {background: rgba(245,158,11,.15); color: #D97706;}
.pill.red {background: rgba(239,68,68,.13); color: #EF4444;}
.pill.grey {background: rgba(128,128,128,.14); color: inherit; opacity: .85;}

.profile {display: flex; gap: 16px; align-items: center;}
.avatar {width: 56px; height: 56px; border-radius: 16px; flex: none; display: flex; align-items: center;
         justify-content: center; font-weight: 700; font-size: 1.15rem; color: #fff;
         background: linear-gradient(135deg, #6366F1, #A855F7);}
.profile .name {font-size: 1.35rem; font-weight: 720; line-height: 1.2;}
.profile .meta {opacity: .65; font-size: .88rem; margin-top: 2px;}

.score {display: flex; align-items: center; gap: 10px; margin: 4px 0 10px;}
.score .bar {flex: 1; height: 7px; border-radius: 7px; background: rgba(128,128,128,.18); overflow: hidden;}
.score .bar > div {height: 100%; border-radius: 7px; background: linear-gradient(90deg, #6366F1, #A855F7);}
.score .num {font-size: .8rem; font-weight: 700; opacity: .8; min-width: 38px; text-align: right;}

.rec-title {display: flex; justify-content: space-between; align-items: baseline; gap: 8px;}
.rec-title .rank {font-size: .78rem; font-weight: 700; color: #6366F1; letter-spacing: .05em;}
.rec-title .prod {font-size: 1.12rem; font-weight: 720;}
.pitch {border-left: 3px solid #6366F1; padding: 6px 12px; margin: 8px 0; background: rgba(99,102,241,.06);
        border-radius: 0 10px 10px 0; font-size: .93rem;}
.muted {opacity: .62; font-size: .85rem;}
.section-label {font-size: .74rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; opacity: .55;
                margin: .4rem 0 .3rem;}
.tool-chip {display: inline-block; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .75rem;
            padding: 1px 8px; border-radius: 6px; background: rgba(128,128,128,.14); margin: 0 4px 4px 0;}
div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.18); border-radius: 12px; padding: 8px 12px;}

/* ---- indigo accent on native widgets (works in Light and Dark) ---- */
button[data-testid="stBaseButton-primary"] {background: #6366F1 !important; border-color: #6366F1 !important; color: #fff !important;}
button[data-testid="stBaseButton-primary"]:hover {background: #4F46E5 !important; border-color: #4F46E5 !important;}
button[data-testid="stBaseButton-secondary"]:hover, button[data-testid="stBaseButton-pills"]:hover {border-color: #6366F1 !important; color: #6366F1 !important;}
label[data-baseweb="checkbox"]:has(input[aria-checked="true"]) > div:first-child {background-color: #6366F1 !important;}
[data-baseweb="tab-highlight"] {background-color: #6366F1 !important;}
button[data-baseweb="tab"][aria-selected="true"] p {color: #6366F1;}
[data-testid="stSlider"] [role="slider"] {background-color: #6366F1 !important; box-shadow: none !important;}
[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div:first-child {background: #6366F1 !important;}
button[data-testid="stBaseButton-segmented_controlActive"], button[data-testid="stBaseButton-pillsActive"] {background: rgba(99,102,241,.14) !important; border-color: #6366F1 !important; color: #6366F1 !important;}
[data-testid="stProgress"] div[role="progressbar"] > div > div > div {background-color: #6366F1 !important;}
a[data-testid="stPageLink-NavLink"]:hover p, [data-testid="stSidebarNav"] a:hover span {color: #6366F1;}
input:focus, textarea:focus, div[data-baseweb="select"] > div:focus-within, div[data-baseweb="input"]:focus-within {border-color: #6366F1 !important;}

/* ---- sidebar ---- */
section[data-testid="stSidebar"] {min-width: 272px;}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {padding-bottom: .6rem;}
[data-testid="stSidebarLogo"], img.stLogo {height: 2.9rem !important; max-height: 2.9rem !important; max-width: 220px !important; width: auto !important;}
[data-testid="stSidebarHeader"] {height: auto !important; min-height: 3.6rem; align-items: center;}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {padding-top: .2rem;}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {margin: .4rem 0;}
.side-label {font-size: .68rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; opacity: .5;
             margin: .9rem 0 .35rem;}
.status {display: flex; align-items: center; gap: 8px; padding: 8px 12px; border-radius: 10px; font-size: .84rem;
         border: 1px solid rgba(128,128,128,.2);}
.status .dot {width: 8px; height: 8px; border-radius: 50%; flex: none;}
.status.on .dot {background: #10B981; box-shadow: 0 0 0 3px rgba(16,185,129,.2);}
.status.off .dot {background: #9CA3AF;}
.status b {font-weight: 650;}
.side-foot {font-size: .72rem; opacity: .45; margin-top: 1.2rem;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def hero(eyebrow: str, title: str, subtitle: str = ""):
    st.markdown(f'<div class="nbp-hero"><div class="eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def kpi(label: str, value, hint: str = ""):
    st.markdown(f'<div class="kpi"><div class="label">{esc(label)}</div><div class="value">{esc(value)}</div>'
                f'<div class="hint">{esc(hint)}</div></div>', unsafe_allow_html=True)


def kpi_row(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            kpi(*item)


def pills(items) -> str:
    """items: list of (text, colour) where colour in '', green, amber, red, grey."""
    return "".join(f'<span class="pill {c}">{esc(t)}</span>' for t, c in items if t)


def score_bar(value: float, label: str = "") -> str:
    pct = max(0, min(100, round(value * 100 if value <= 1 else value)))
    return (f'<div class="score"><div class="bar"><div style="width:{pct}%"></div></div>'
            f'<div class="num">{esc(label or f"{pct}%")}</div></div>')


def section(label: str):
    st.markdown(f'<div class="section-label">{esc(label)}</div>', unsafe_allow_html=True)


def initials(name: str) -> str:
    parts = [p for p in str(name).split() if p[:1].isalpha()]
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper() if parts else "?"


# ---------------- branding & theme ----------------
PAGE_PATHS = ["", "home", "customer", "leads", "outreach", "copilot"]


def current_theme() -> str:
    t = getattr(st.context, "theme", None)
    return (getattr(t, "type", None) or "light") if t is not None else "light"


def logo():
    st.logo(str(ASSETS / f"logo_{current_theme()}.svg"), size="large", icon_image=str(ASSETS / "logo_icon.svg"))


def apply_theme(name: str):
    """Switch Streamlit's built-in Light/Dark theme (the same setting as ⋮ → Settings → Theme).
    Streamlit has no Python API for this, so we write its theme preference to the browser's localStorage
    for every page path and reload. The customer selection survives via the ?cid= query parameter."""
    value = json.dumps({"name": "Dark" if name == "dark" else "Light"})
    paths = json.dumps(PAGE_PATHS)
    components.html(f"""<script>
      const w = window.parent, v = {json.dumps(value)};
      const paths = new Set({paths}.map(p => "/" + p));
      paths.add(w.location.pathname);
      paths.forEach(p => {{ w.localStorage.setItem("stActiveTheme-" + p + "-v1", v); }});
      w.location.reload();
    </script>""", height=0)


def side_label(text: str):
    st.markdown(f'<div class="side-label">{esc(text)}</div>', unsafe_allow_html=True)


def status(on: bool, text: str):
    st.markdown(f'<div class="status {"on" if on else "off"}"><span class="dot"></span><span>{text}</span></div>',
                unsafe_allow_html=True)


def hbar(data, category: str, value: str, color: str = ACCENT, height: int = 300, fmt: str = ",.0f"):
    """Sorted horizontal bar chart with full labels (Altair, follows the Streamlit theme)."""
    import altair as alt
    bar = alt.Chart(data).mark_bar(cornerRadiusEnd=4, color=color, height={"band": 0.7}).encode(
        x=alt.X(f"{value}:Q", title=None, axis=alt.Axis(grid=True, tickCount=5, labelFlush=False),
                scale=alt.Scale(domain=[0, float(data[value].max()) * 1.15], nice=False)),
        y=alt.Y(f"{category}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False)),
        tooltip=[alt.Tooltip(category), alt.Tooltip(value, format=fmt)])
    ink = "#E5E7EB" if current_theme() == "dark" else "#374151"
    text = bar.mark_text(align="left", dx=4, fontSize=11, color=ink).encode(text=alt.Text(f"{value}:Q", format=fmt))
    st.altair_chart((bar + text).properties(height=height), theme="streamlit", use_container_width=True)
