"""Shared, cached resources and session helpers used by every page."""
import pandas as pd
import streamlit as st

import config
from engine.agent import CopilotTools, build_copilot
from engine.agents import JarvisTools, build_agent
from engine.intelligence import IntelligenceEngine
from engine.llm import LLMError, credentials_available, get_provider
from engine.pipeline import Recommender
from engine.portfolio import load_features, score_portfolio
from engine.retriever import Retriever
from engine.scorer import Scorer

PAGES = {
    "home": "ui/pages/home.py",
    "customer": "ui/pages/customer.py",
    "scenario": "ui/pages/scenario.py",
    "risk": "ui/pages/risk.py",
    "leads": "ui/pages/leads.py",
    "outreach": "ui/pages/outreach.py",
    "copilot": "ui/pages/copilot.py",
}


@st.cache_resource
def retriever() -> Retriever:
    return Retriever()


@st.cache_resource
def scorer() -> Scorer:
    return Scorer()


@st.cache_resource(show_spinner="Building digital twins: scoring, forecasting and training the attrition model...")
def engine() -> IntelligenceEngine:
    return IntelligenceEngine(scorer=scorer())


@st.cache_resource(show_spinner="Scoring the whole portfolio...")
def portfolio():
    feats = load_features()
    return score_portfolio(feats, scorer()), feats


@st.cache_data
def customer_options() -> pd.DataFrame:
    return retriever()._q("SELECT customer_id, name, city, segment FROM customers ORDER BY customer_id")


def init_session():
    qp_cid = st.query_params.get("cid")
    if qp_cid and st.session_state.get("cid") is None:
        st.session_state["cid"] = qp_cid
    for k, v in {"cid": None, "results": {}, "chats": {}, "copilot_msgs": [], "provider": config.LLM_PROVIDER,
                 "api_key": "", "use_llm": True, "outreach_target": None}.items():
        st.session_state.setdefault(k, v)


def llm_settings():
    s = st.session_state
    return s["provider"], (s["api_key"] or None), s["use_llm"] and credentials_available(s["provider"], s["api_key"])


def recommender() -> Recommender:
    provider, key, use = llm_settings()
    sig = (provider, key, use)
    if st.session_state.get("_rec_sig") != sig:
        st.session_state["_rec"] = Recommender(use_llm=use, provider=provider, api_key=key,
                                               retriever=retriever(), scorer=scorer())
        st.session_state["_rec_sig"] = sig
        st.session_state["results"] = {}
    return st.session_state["_rec"]


def text_llm():
    """Provider for free-text generation (Outreach Studio), or None when offline."""
    provider, key, use = llm_settings()
    return get_provider(provider, key) if use else None


def jarvis_tools() -> JarvisTools:
    pf, feats = portfolio()
    return JarvisTools(engine(), CopilotTools(retriever(), scorer(), pf, len(feats)))


def agent(kind: str):
    """JARVIS / Agent 1 / Agent 2 chat agent (Gemini function calling), one per kind per session."""
    provider, key, use = llm_settings()
    if not use or provider != "gemini":
        return None
    sig = (key, kind)
    agents = st.session_state.setdefault("_agents", {})
    if sig not in agents:
        try:
            agents[sig] = build_agent(kind, key, jarvis_tools())
        except LLMError:
            return None
    return agents[sig]


def row(cid: str) -> pd.DataFrame:
    t = engine().table
    return t[t["customer_id"] == cid]


def copilot():
    provider, key, use = llm_settings()
    if not use or provider != "gemini":
        return None
    sig = (provider, key)
    if st.session_state.get("_cop_sig") != sig:
        pf, feats = portfolio()
        try:
            st.session_state["_cop"] = build_copilot(key, CopilotTools(retriever(), scorer(), pf, len(feats)))
        except LLMError:
            st.session_state["_cop"] = None
        st.session_state["_cop_sig"] = sig
        st.session_state["copilot_msgs"] = []
    return st.session_state["_cop"]


def result(cid: str):
    rec = recommender()
    key = f"{cid}|{rec.mode}|{st.session_state['provider']}"
    if key not in st.session_state["results"]:
        with st.spinner("Retrieving customer data and generating recommendations..."):
            st.session_state["results"][key] = rec.recommend(cid)
    return key, st.session_state["results"][key]


def set_customer(cid: str):
    st.session_state["cid"] = cid
    st.query_params["cid"] = cid          # survives a page reload (e.g. theme switch)


def open_customer(cid: str):
    set_customer(cid)
    st.switch_page(PAGES["customer"])


def open_outreach(cid: str, product_code: str):
    set_customer(cid)
    st.session_state["outreach_target"] = (cid, product_code)
    st.switch_page(PAGES["outreach"])


def feedback_stats():
    if not config.FEEDBACK_PATH.exists():
        return None
    df = pd.read_csv(config.FEEDBACK_PATH)
    if df.empty:
        return None
    return {"total": len(df), "accept_rate": (df["action"] == "accept").mean(), "df": df}
