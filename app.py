"""PROJECT JARVIS - Agentic Banking Digital Twin. Streamlit entry point.  Run:  streamlit run app.py

Pages: Command Center · Customer Twin · Scenario Lab · Risk Radar · Lead Finder · Outreach Studio · JARVIS Agents.
The sidebar (logo, demo customers, AI engine status/settings, light/dark switch) is shared by every page.
"""
import streamlit as st

import config
from engine.llm import PROVIDERS, credentials_available
from ui import state
from ui.theme import apply_theme, current_theme, inject_css, logo, side_label, status

st.set_page_config(page_title="JARVIS · Banking Digital Twin", page_icon=":material/insights:", layout="wide")

if not config.DB_PATH.exists():
    st.error(f"Knowledge base not found at `{config.DB_PATH}`. Run `python data/generate_data.py` first.")
    st.stop()

inject_css()
state.init_session()

pages = {
    "": [st.Page(state.PAGES["home"], title="Command Center", icon=":material/space_dashboard:", default=True)],
    "Agent 1 · Intelligence": [
        st.Page(state.PAGES["customer"], title="Customer Twin", icon=":material/person_search:"),
        st.Page(state.PAGES["risk"], title="Risk Radar", icon=":material/radar:"),
    ],
    "Agent 2 · Decisions": [
        st.Page(state.PAGES["scenario"], title="Scenario Lab", icon=":material/science:"),
        st.Page(state.PAGES["leads"], title="Lead Finder", icon=":material/target:"),
        st.Page(state.PAGES["outreach"], title="Outreach Studio", icon=":material/edit_note:"),
    ],
    "Ask": [st.Page(state.PAGES["copilot"], title="JARVIS Agents", icon=":material/smart_toy:")],
}
nav = st.navigation(pages)

logo()

with st.sidebar:
    # ---- quick jump to planted demo customers ----
    side_label("Demo customers")
    demo = state.retriever().demo_customers(per_persona=1)
    labels = {f"{r.persona.replace('_', ' ').title()} · {r.customer_id}": r.customer_id for r in demo.itertuples()}
    pick = st.selectbox("Demo customer", list(labels), index=None, placeholder="Jump to a persona...",
                        label_visibility="collapsed")
    if pick and st.session_state.get("_last_pick") != pick:
        st.session_state["_last_pick"] = pick
        state.open_customer(labels[pick])

    # ---- AI status + settings ----
    side_label("AI engine")
    rec = state.recommender()
    if rec.mode == "llm":
        status(True, f"<b>{PROVIDERS[st.session_state['provider']].split()[-1]}</b> · {rec.llm.model}")
    else:
        status(False, "<b>Offline</b> · rules + templates")
    with st.popover("AI settings", icon=":material/tune:", width="stretch"):
        names = list(PROVIDERS)
        st.session_state["provider"] = st.selectbox(
            "Provider", names, index=names.index(st.session_state["provider"]), format_func=PROVIDERS.get)
        st.session_state["api_key"] = st.text_input(
            "API key", value=st.session_state["api_key"], type="password",
            help="Or set GEMINI_API_KEY / ANTHROPIC_API_KEY in the environment (survives page reloads).")
        has = credentials_available(st.session_state["provider"], st.session_state["api_key"])
        st.session_state["use_llm"] = st.toggle("Use AI", value=has and st.session_state["use_llm"], disabled=not has)
        if not has:
            st.caption("No key found - the app runs in offline mode.")

    # ---- appearance ----
    side_label("Appearance")
    now = current_theme()
    dark = st.toggle(":material/dark_mode: Dark mode", value=(now == "dark"), key="theme_dark")
    if dark != (now == "dark"):
        apply_theme("dark" if dark else "light")

    st.markdown('<div class="side-foot">Synthetic data · prototype · v1.0</div>', unsafe_allow_html=True)

nav.run()
