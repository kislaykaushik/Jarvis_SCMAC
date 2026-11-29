"""JARVIS Agents: chat with the orchestrator, Agent 1 (Customer Intelligence) or Agent 2 (Digital Twin & Decision).
Each agent plans, calls tools over the digital twin, and answers; tool calls are shown with their owning agent."""
import streamlit as st

from engine.agents import AGENT_LABELS
from engine.llm import LLMError
from ui import state
from ui.theme import esc, hero

hero("JARVIS Agents", "Ask. JARVIS plans, simulates and recommends.",
     "Agent 1 understands and forecasts customers; Agent 2 simulates scenarios and picks the next best action; "
     "JARVIS orchestrates both. Every number comes from a tool call.")

kind = st.segmented_control("Agent", list(AGENT_LABELS), format_func=AGENT_LABELS.get, default="jarvis",
                            key="agent_kind", label_visibility="collapsed") or "jarvis"
agent = state.agent(kind)
if agent is None:
    provider, _, use = state.llm_settings()
    msg = ("The agents need an AI key: add a Gemini key in the sidebar under **AI settings**." if not use else
           "The agents run on Gemini function calling: switch the provider to **Google Gemini** in the sidebar.")
    st.info(msg, icon=":material/key:")
    st.stop()

owner = state.jarvis_tools().owner()
e = state.engine()
risky = e.at_risk("attrition", limit=1).iloc[0]["customer_id"]
aum_risk = e.at_risk("aum", limit=1).iloc[0]["customer_id"]
STARTERS = {
    "jarvis": ["Give me today's briefing: biggest risks, opportunities and what to do first",
               "If competitors start a rate war (+75 bps), who should I call first and what should I offer?",
               f"Simulate a recession for {risky} and recommend the best action",
               "Which segment loses the most value in an equity crash, and how do we protect it?",
               "Find HNI customers whose AUM is eroding and propose actions",
               "How does the attrition model work and how accurate is it?"],
    "intelligence": [f"Profile {risky}: scores, 3-month forecast and why they might leave",
                     "Top 5 customers by value at risk", f"Forecast AUM for {aum_risk} and explain the trend",
                     "Which affluent customers are best for cross-sell right now?", "What does the macro picture look like?",
                     "Find customers whose deposits will fall most in 3 months"],
    "twin": ["What happens to the whole book if RBI hikes 50 bps?",
             f"Compare Baseline, Recession and Equity crash -20% for {aum_risk}",
             f"Next best actions for {risky} under a competitor rate war",
             "Stress test: equity -30% and income -15% - portfolio impact",
             "Which scenario destroys the most value and why?",
             f"Simulate a salary-account migration wave for {risky}"],
}
msgs_all = st.session_state.setdefault("agent_msgs", {})
msgs = msgs_all.setdefault(kind, [])

top = st.columns([5, 1])
top[0].caption(f"Talking to **{AGENT_LABELS[kind]}** · {len(agent.tools)} tools")
if top[1].button("New chat", icon=":material/add_comment:", width="stretch"):
    agent.reset()
    msgs.clear()
    st.rerun()

if not msgs:
    st.caption("Try asking:")
    cols = st.columns(3)
    for i, q in enumerate(STARTERS[kind]):
        if cols[i % 3].button(q, key=f"starter-{kind}-{i}", width="stretch"):
            st.session_state["_agent_q"] = q


def chips(calls):
    return "".join(f'<span class="tool-chip" title="{esc(owner.get(c["name"], ""))}">'
                   f'{esc(owner.get(c["name"], "tool").split(" · ")[0])} → {esc(c["name"])}'
                   f'({esc(", ".join(f"{k}={v}" for k, v in c["args"].items()))})</span>' for c in calls)


for m in msgs:
    with st.chat_message(m["role"], avatar=":material/smart_toy:" if m["role"] == "assistant" else None):
        if m.get("tools"):
            st.markdown(chips(m["tools"]), unsafe_allow_html=True)
        st.markdown(m["content"])

q = st.chat_input(f"Ask {AGENT_LABELS[kind].split(' · ')[0]}...") or st.session_state.pop("_agent_q", None)
if q:
    msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        with st.status("Planning · calling tools · simulating...", expanded=False) as status:
            try:
                answer, calls = agent.send(q)
                status.update(label=f"Done · {len(calls)} tool call(s)", state="complete")
            except LLMError as ex:
                answer, calls = f"Sorry, the AI service is unavailable right now ({ex}).", []
                status.update(label="AI unavailable", state="error")
            if calls:
                st.markdown(chips(calls), unsafe_allow_html=True)
        st.markdown(answer)
    msgs.append({"role": "assistant", "content": answer, "tools": calls})
