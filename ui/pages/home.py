"""Command Center: book-level digital twin - KPIs vs 3-month forecast, macro, alerts, risk/opportunity matrix."""
import streamlit as st

from engine.formatting import inr
from ui import charts, state
from ui.theme import esc, hero, kpi_row, pills, section

e = state.engine()
t, k, m = e.table, e.kpis(), e.macro
fb = state.feedback_stats()

hero("Command Center", "Your book of business - today and 3 months ahead",
     "Every customer has a living digital twin. JARVIS predicts, simulates and recommends before value leaks.")

dep_chg = (k["deposits_f3"] / k["deposits"] - 1) * 100
aum_chg = (k["aum_f3"] / k["aum"] - 1) * 100
kpi_row([
    ("Deposits (CASA + TD)", inr(k["deposits"]), f"3m forecast {dep_chg:+.1f}% → {inr(k['deposits_f3'])}"),
    ("Assets under mgmt", inr(k["aum"]), f"3m forecast {aum_chg:+.1f}% → {inr(k['aum_f3'])}"),
    ("Annual profit", inr(k["annual_profit"]), f"next 3m revenue {inr(k['revenue_f3m'])}"),
    ("Value at risk", inr(k["value_at_risk"]), f"{k['high_attrition']} customers at high attrition risk"),
    ("Opportunities", f"{k['opportunities']:,}", f"{k['aum_erosion']} AUM-erosion alerts"),
])
st.write("")

# ---- macro intelligence strip ----
last, prev = m.iloc[-1], m.iloc[-4]
gap = (last["competitor_fd_rate_1y"] - last["bank_fd_rate_1y"]) * 100
nifty3 = (last["nifty_index"] / prev["nifty_index"] - 1) * 100
with st.container(border=True):
    section(f"External intelligence · macro & market · {last['month']}")
    c = st.columns(6)
    c[0].metric("Repo rate", f"{last['repo_rate']:.2f}%", f"{last['repo_rate'] - prev['repo_rate']:+.2f} pp (3m)",
                delta_color="off")
    c[1].metric("CPI inflation", f"{last['cpi_inflation']:.1f}%", f"{last['cpi_inflation'] - prev['cpi_inflation']:+.1f} pp",
                delta_color="inverse")
    c[2].metric("Nifty 50", f"{last['nifty_index']:,.0f}", f"{nifty3:+.1f}% (3m)")
    c[3].metric("10y G-sec", f"{last['gsec_10y']:.2f}%", f"{last['gsec_10y'] - prev['gsec_10y']:+.2f} pp", delta_color="off")
    c[4].metric("Competitor FD premium", f"{gap:+.0f} bps", "deposit leakage pressure" if gap > 0 else "we lead",
                delta_color="inverse" if gap > 0 else "normal")
    c[5].metric("Unemployment", f"{last['unemployment_rate']:.1f}%", f"GDP {last['gdp_growth']:.1f}%", delta_color="off")

st.write("")
left, right = st.columns([3, 2], gap="large")
with left, st.container(border=True):
    section("Risk × value matrix · every customer (bubble = relationship value)")
    charts.risk_matrix(t)
    st.caption("Top-right = valuable customers about to leave: act first. Dashed line = 50% attrition probability.")
with right, st.container(border=True):
    section("Proactive alerts · highest value at risk")
    for r in e.at_risk("attrition", limit=6).to_dict("records"):
        with st.container(border=True):
            a, b = st.columns([3, 1], vertical_alignment="center")
            a.markdown(f"**{esc(r['name'])}** · <span class='muted'>{r['customer_id']} · {r['segment']}</span><br>"
                       + pills([(f"{r['attrition_prob']:.0%} churn risk", "red" if r['attrition_prob'] >= .5 else "amber"),
                                (f"VaR {inr(r['value_at_risk'])}", "grey")] + [(x, "amber") for x in r["risk_flags"][:2]]),
                       unsafe_allow_html=True)
            if b.button("Twin", key=f"alert-{r['customer_id']}", icon=":material/arrow_forward:", width="stretch"):
                state.open_customer(r["customer_id"])

st.write("")
with st.container(border=True):
    section("Segments · today vs 3-month outlook")
    seg = t.groupby("segment").agg(
        customers=("customer_id", "count"), deposits=("casa_balance", "sum"), deposits_f3=("balance_f3", "sum"),
        aum=("aum_current", "sum"), aum_f3=("aum_f3", "sum"), profit=("annual_profit", "sum"),
        value_at_risk=("value_at_risk", "sum"), high_risk=("attrition_band", lambda s: int((s == "High").sum())),
        avg_health=("health_score", "mean")).reindex(["HNI", "Affluent", "Mass Affluent", "Mass"]).reset_index()
    seg["CASA 3m"] = ((seg["deposits_f3"] / seg["deposits"] - 1) * 100).round(1)
    seg["AUM 3m"] = ((seg["aum_f3"] / seg["aum"].replace(0, float("nan")) - 1) * 100).round(1)
    view = seg.assign(**{c: seg[c].map(inr) for c in ["deposits", "aum", "profit", "value_at_risk"]})
    st.dataframe(view[["segment", "customers", "deposits", "CASA 3m", "aum", "AUM 3m", "profit", "value_at_risk",
                       "high_risk", "avg_health"]], hide_index=True, width="stretch",
                 column_config={"CASA 3m": st.column_config.NumberColumn("CASA 3m fc", format="%+.1f%%"),
                                "AUM 3m": st.column_config.NumberColumn("AUM 3m fc", format="%+.1f%%"),
                                "value_at_risk": "Value at risk", "high_risk": "High risk",
                                "avg_health": st.column_config.ProgressColumn("Health", min_value=0, max_value=100,
                                                                              format="%.0f")})

st.write("")
section("Workspace")
cols = st.columns(4)
tiles = [
    ("customer", ":material/person_search:", "Customer Twin", "360°, predictive scores, 3-month forecasts, NBA."),
    ("scenario", ":material/science:", "Scenario Lab", "What-if rates, markets, recession, rate wars - simulate & decide."),
    ("risk", ":material/radar:", "Risk Radar", "Attrition, AUM erosion, deposit outflow and growth lists."),
    ("copilot", ":material/smart_toy:", "JARVIS Agents", "Ask the orchestrator, Agent 1 or Agent 2 anything."),
]
for col, (key, icon, title, desc) in zip(cols, tiles):
    with col, st.container(border=True, height=150):
        st.markdown(f"**{icon} {title}**")
        st.caption(desc)
        st.page_link(state.PAGES[key], label="Open", icon=":material/arrow_forward:")
if fb:
    st.caption(f"Feedback loop: {fb['total']} RM decisions logged · acceptance {fb['accept_rate']:.0%}")
