"""Customer Twin: 360° profile, Agent 1 intelligence (scores, drivers, 3-month forecasts), product needs,
Next Best Actions from Agent 2, and a follow-up chat."""
import json

import pandas as pd
import streamlit as st

from engine import nba
from engine.formatting import inr
from engine.pipeline import log_feedback
from engine.retriever import PRODUCT_LABELS
from engine.twin import PRESETS
from ui import charts, state
from ui.theme import esc, hero, initials, kpi_row, pills, score_bar, section

opts = state.customer_options()
labels = [f"{r.customer_id} · {r.name} · {r.city}" for r in opts.itertuples()]
ids = opts["customer_id"].tolist()
cur = st.session_state["cid"]

hero("Customer Twin", "One customer, fully understood - and simulated",
     "Agent 1 profiles, scores and forecasts the customer; Agent 2 decides the next best action.")
choice = st.selectbox("Find a customer", labels, index=ids.index(cur) if cur in ids else None,
                      placeholder="Type an ID or name, e.g. C000038 or Sharma", label_visibility="collapsed")
if choice is None:
    st.info("Pick a customer above, an alert on the Command Center, or a demo persona in the sidebar.",
            icon=":material/info:")
    st.stop()
cid = choice.split(" · ")[0]
if cid != st.session_state["cid"] or st.query_params.get("cid") != cid:
    state.set_customer(cid)

e = state.engine()
r = e.row(cid)
trow = state.row(cid)
ctx = state.retriever().get_context(cid)
f, prof = ctx.features, ctx.profile

# ---------------- header ----------------
with st.container(border=True):
    a, b = st.columns([3, 2], vertical_alignment="center")
    with a:
        life = str(f["life_event"]).replace("_", " ")
        tags = pills([(f["segment"], ""), (f"CIBIL {int(f['cibil_score'])}",
                       "green" if f["cibil_score"] >= 750 else "amber" if f["cibil_score"] >= 680 else "red"),
                      (f"Risk appetite: {f['risk_profile']}", "grey"),
                      (f"Life event: {life}", "amber") if f["life_event"] != "none" else ("", "")]
                     + [(x, "red") for x in r["risk_flags"]] + [(x, "green") for x in r["opportunity_flags"]])
        st.markdown(
            f'<div class="profile"><div class="avatar">{esc(initials(prof["name"]))}</div><div>'
            f'<div class="name">{esc(prof["name"])}</div>'
            f'<div class="meta">{cid} · {int(f["age"])} · {esc(prof["occupation"])} · {esc(prof["city"])} · '
            f'{esc(f["marital_status"])}, {int(f["dependants"])} dependant(s) · {int(f["tenure_years"])} yrs with bank</div>'
            f'<div style="margin-top:8px">{tags}</div></div></div>', unsafe_allow_html=True)
    with b:
        held = [PRODUCT_LABELS.get(h["product_code"], h["product_code"]) for h in ctx.products_held]
        if f["td_count"]:
            held.append(f"{int(f['td_count'])} Term Deposit(s)")
        section("Products held")
        st.markdown(pills([(h, "grey") for h in held]) or '<span class="muted">None</span>', unsafe_allow_html=True)
        section("Relationship")
        st.markdown(f"TRV **{inr(r['total_relationship_value'])}** · profit **{inr(r['annual_profit'])}/yr** · "
                    f"CLV(3y) **{inr(r['clv_3y'])}**")

kpi_row([
    ("Attrition risk · 3m", f"{r['attrition_prob']:.0%}", f"{r['attrition_band']} · value at risk {inr(r['value_at_risk'])}"),
    ("Health score", f"{int(r['health_score'])}/100", f"engagement {int(r['engagement_score'])}/100"),
    ("CASA · 3m forecast", inr(r["balance_f3"]), f"{r['balance_change_3m_fc_pct']:+.0f}% vs today"),
    ("AUM · 3m forecast", inr(r["aum_f3"]) if r["aum_current"] else "—",
     f"{r['aum_change_3m_fc_pct']:+.0f}% vs today" if r["aum_current"] else "no investments"),
    ("Cross-sell", f"{int(r['cross_sell_score'])}/100", r["top_product"] or "no eligible product"),
])
st.write("")

tabs = st.tabs([":material/insights: Intelligence", ":material/show_chart: Forecasts", ":material/bolt: Next best action",
                ":material/auto_awesome: Product needs", ":material/forum: Ask", ":material/code: Under the hood"])

# ---------------- Agent 1: intelligence ----------------
with tabs[0]:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1, st.container(border=True):
        section("Why this attrition prediction · model drivers")
        charts.drivers(e.drivers(cid, k=7), height=240)
        st.caption(f"Logistic model trained on historical churn (holdout AUC {e.model.auc:.2f}). Red pushes the "
                   f"3-month churn probability up, green pulls it down.")
    with c2, st.container(border=True):
        section("Predictive scores")
        for label, val, note in [
            ("Attrition probability (3m)", r["attrition_prob"], r["attrition_band"]),
            ("Relationship health", r["health_score"] / 100, ""),
            ("Engagement", r["engagement_score"] / 100, f"{int(f['app_logins_30d'])} logins / 30d"),
            ("Cross-sell propensity", r["cross_sell_score"] / 100, r["top_product"]),
            ("Profitability percentile", r["profit_percentile"] / 100, inr(r["annual_profit"]) + "/yr")]:
            st.markdown(f"<span class='muted'>{esc(label)} · {esc(note)}</span>{score_bar(val)}", unsafe_allow_html=True)
        section("Financial behaviour · last 3 months")
        st.markdown(f"- Inflow **{inr(r['avg_inflow_3m'])}**/m · outflow **{inr(r['avg_outflow_3m'])}**/m · "
                    f"savings rate **{r['savings_rate']:.0%}**\n- Spend trend **{r['spend_trend_pct']:+.0f}%** · "
                    f"salary {'**stopped**' if r['salary_stopped_flag'] else 'regular' if r['salary_credit_flag'] else 'n/a'}"
                    f"\n- Complaints **{int(r['complaints_90d'])}** · FOIR **{r['foir']:.0%}**")

# ---------------- Agent 1: forecasts ----------------
with tabs[1]:
    st.caption("Damped-trend forecasts for the next 3 months; shaded band = 80% range. Solid = actual, dashed = forecast.")
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        section("CASA balance (₹ L)")
        charts.forecast(e.forecast_frame(cid, "balance"))
    with b, st.container(border=True):
        section("Assets under management (₹ L)")
        if r["aum_current"]:
            charts.forecast(e.forecast_frame(cid, "aum"), color=charts.PURPLE)
        else:
            st.info("No investments with the bank yet.", icon=":material/savings:")
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        section("Monthly inflows (₹ L)")
        charts.forecast(e.forecast_frame(cid, "inflow"), color=charts.GREEN)
    with b, st.container(border=True):
        section("Monthly outflows (₹ L)")
        charts.forecast(e.forecast_frame(cid, "outflow"), color=charts.RED)
    st.markdown(f"**Next 3 months:** net flow {inr(r['net_flow_f3m'])} · projected revenue {inr(r['revenue_f3m'])}")

# ---------------- Agent 2: NBA ----------------
with tabs[2]:
    names = list(PRESETS)
    sc_name = st.selectbox("Under which scenario?", names, index=0,
                           help="Agent 2 simulates each candidate action on the digital twin under this scenario.")
    sc = PRESETS[sc_name]
    st.caption(sc.description)
    recs = nba.recommend(trow, sc, state.scorer())
    cols = st.columns(min(len(recs), 4), gap="medium")
    for col, d in zip(cols, recs):
        with col, st.container(border=True):
            st.markdown(f'<div class="rec-title"><span class="rank">NBA</span></div>'
                        f'<div class="rec-title"><span class="prod">{esc(d["action"])}</span></div>',
                        unsafe_allow_html=True)
            st.metric("Expected net value", inr(d["net_value"]),
                      f"ROI {d['roi_multiple']}x" if d.get("roi_multiple") else None, delta_color="off")
            st.markdown(f"<span class='muted'>{esc(d['why'])}</span>", unsafe_allow_html=True)
            st.markdown(f"- Attrition **{d['attrition_before']:.0%} → {d['attrition_after']:.0%}**\n"
                        f"- Deposits {inr(d['deposits_delta'])} · AUM {inr(d['aum_delta'])}\n"
                        f"- Revenue (3m) {inr(d['revenue_delta_3m'])} · cost {inr(d['cost'])}"
                        + (f"\n- Customer wealth gain {inr(d['customer_wealth_gain'])}" if d.get("customer_wealth_gain") else ""))
            if d["code"] != "NO_ACTION" and st.button("Approve action", key=f"nba-{cid}-{d['code']}",
                                                      icon=":material/task_alt:", width="stretch"):
                log_feedback(cid, d["code"], "approve_nba", f"scenario:{sc_name}")
                st.toast(f"Approved: {d['action']}", icon=":material/check_circle:")
    st.page_link(state.PAGES["scenario"], label="Open Scenario Lab for a full what-if simulation",
                 icon=":material/science:")

# ---------------- products (RAG recommender) ----------------
with tabs[3]:
    key, res = state.result(cid)
    for w in res.warnings:
        st.warning(w, icon=":material/warning:")
    if res.summary:
        st.markdown(f'<div class="pitch">{esc(res.summary)}</div>', unsafe_allow_html=True)
    cols = st.columns(max(1, len(res.recommendations)), gap="medium")
    for col, rec in zip(cols, res.recommendations):
        sp = next(s for s in res.shortlist if s.code == rec.product_code)
        with col, st.container(border=True):
            st.markdown(f'<div class="rec-title"><span class="rank">#{rec.rank} · {esc(sp.product["category"].upper())}'
                        f'</span></div><div class="rec-title"><span class="prod">{esc(rec.product_name)}</span></div>'
                        f'{score_bar(rec.confidence, f"{rec.confidence:.0%}")}', unsafe_allow_html=True)
            section("Why this customer")
            st.markdown("\n".join(f"- {w}" for w in rec.why))
            section("Suggested pitch")
            st.markdown(f'<div class="pitch">{esc(rec.pitch)}</div>', unsafe_allow_html=True)
            st.markdown(f"**Next step** · {rec.next_step}")
            with st.expander("Likely objection"):
                st.write(rec.objection_handling)
            b1, b2, b3 = st.columns(3)
            for c, (act, icon) in zip((b1, b2, b3), [("Accept", ":material/thumb_up:"), ("Reject", ":material/thumb_down:"),
                                                     ("Later", ":material/schedule:")]):
                if c.button(act, key=f"{key}-{rec.product_code}-{act}", icon=icon, width="stretch"):
                    log_feedback(cid, rec.product_code, act.lower(), res.mode)
                    st.toast(f"Logged: {act} · {rec.product_name}", icon=":material/check_circle:")
            if st.button("Draft outreach", key=f"{key}-{rec.product_code}-out", icon=":material/edit_note:",
                         type="primary", width="stretch"):
                state.open_outreach(cid, rec.product_code)
    st.caption(f"Generated in {res.latency_s}s · {res.mode.upper()} mode"
               + (f" · {res.llm_meta.get('model')}" if res.llm_meta else "")
               + (" · cached" if res.llm_meta.get("cached") else ""))

# ---------------- chat (Agent 1 with this customer in focus) ----------------
with tabs[4]:
    ag = state.agent("intelligence")
    history = st.session_state["chats"].setdefault(f"twin|{cid}", [])
    if ag is None:
        st.info("Add a Gemini key in the sidebar (AI settings) to chat with Agent 1 about this customer.",
                icon=":material/key:")
    else:
        if not history:
            q_cols = st.columns(3)
            for c, q in zip(q_cols, ["Why is this customer at risk and what will happen in 3 months?",
                                     "What products does this customer need next?",
                                     "Summarise this customer for my manager in 4 bullets"]):
                if c.button(q, key=f"starter-{cid}-{q}", width="stretch"):
                    st.session_state["_pending_q"] = q
        box = st.container(height=420, border=False)
        for msg in history:
            box.chat_message(msg["role"]).markdown(msg["content"])
        q = st.chat_input("Ask Agent 1 about this customer...", key=f"chat-{cid}") or st.session_state.pop("_pending_q", None)
        if q:
            box.chat_message("user").markdown(q)
            with box.chat_message("assistant", avatar=":material/insights:"), st.spinner("Agent 1 is analysing..."):
                try:
                    ans, _ = ag.send(f"[Customer in focus: {cid}] {q}")
                except Exception as ex:   # noqa: BLE001 - surface any provider error in the chat
                    ans = f"AI unavailable right now: {ex}"
                st.markdown(ans)
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]

# ---------------- debug ----------------
with tabs[5]:
    st.caption("Exactly what the agents see - for transparency during demos.")
    section("Agent 1 intelligence report (JSON)")
    st.json(e.report(cid), expanded=False)
    section("Retrieved fact sheet")
    st.code(ctx.fact_sheet, language="text", wrap_lines=True)
