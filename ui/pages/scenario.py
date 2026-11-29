"""Scenario Lab (Agent 2): what-if simulation for one customer or the whole book, outcome comparison,
risk & financial impact, Monte Carlo ranges and optimal Next Best Actions."""
import pandas as pd
import streamlit as st

from engine import nba
from engine.formatting import inr
from engine.twin import ELASTICITY, PRESETS, Scenario, compare, monte_carlo, portfolio_impact, simulate
from ui import charts, state
from ui.theme import esc, hero, kpi_row, section

hero("Scenario Lab", "Simulate the future before it happens",
     "Agent 2 runs market, economic, rate, behavioural and business shocks through every customer's digital twin.")

e = state.engine()
t = e.table

# ---------------- scenario builder ----------------
with st.container(border=True):
    a, b = st.columns([2, 3], gap="large")
    with a:
        section("1 · Scope")
        scope = st.segmented_control("Scope", ["Whole book", "One customer"], default="Whole book",
                                     label_visibility="collapsed", key="scn_scope") or "Whole book"
        cid = None
        if scope == "One customer":
            opts = state.customer_options()
            ids = opts["customer_id"].tolist()
            labels = [f"{r.customer_id} · {r.name} · {r.city}" for r in opts.itertuples()]
            cur = st.session_state["cid"]
            pick = st.selectbox("Customer", labels, index=ids.index(cur) if cur in ids else 0)
            cid = pick.split(" · ")[0]
        section("2 · Scenario")
        preset = st.selectbox("Preset", [n for n in PRESETS if n != "Baseline"], index=4, key="scn_preset")
        base = PRESETS[preset]
        st.caption(base.description)
    with b:
        section("3 · Tune the shock (optional)")
        c1, c2 = st.columns(2)
        sc = Scenario(
            name=preset,
            rate_change_bps=c1.slider("Policy rate change (bps)", -150, 150, int(base.rate_change_bps), 25),
            equity_shock_pct=c2.slider("Equity market move (%)", -40, 30, int(base.equity_shock_pct), 1),
            inflation_change_pct=c1.slider("Inflation change (pp)", -2.0, 4.0, float(base.inflation_change_pct), 0.5),
            income_shock_pct=c2.slider("Customer income shock (%)", -40, 20, int(base.income_shock_pct), 1),
            competitor_gap_bps=c1.slider("Competitor deposit premium (bps)", 0, 200, int(base.competitor_gap_bps), 25),
            spend_change_pct=c2.slider("Spend change (%)", -30, 30, int(base.spend_change_pct), 1),
            salary_switch_prob=c1.slider("Salary-account switch probability", 0.0, 0.6, float(base.salary_switch_prob), 0.05),
            description=base.description)
        if sc.as_dict() != base.as_dict():
            sc.name = f"{preset} (tuned)"
        with c2.expander("Model assumptions"):
            st.json(ELASTICITY, expanded=False)

st.write("")
# =============================== whole book ===============================
if scope == "Whole book":
    r = portfolio_impact(t, sc)
    d_dep, d_aum = r["deposits_scn"] - r["deposits_base"], r["aum_scn"] - r["aum_base"]
    d_rev, d_val = r["revenue_scn"] - r["revenue_base"], r["value_scn"] - r["value_base"]
    kpi_row([
        ("Deposits impact", inr(d_dep), f"{d_dep / r['deposits_base'] * 100:+.2f}% vs baseline"),
        ("AUM impact", inr(d_aum), f"{d_aum / max(r['aum_base'], 1) * 100:+.2f}% vs baseline"),
        ("Revenue · next 3m", inr(d_rev), f"{d_rev / r['revenue_base'] * 100:+.2f}%"),
        ("Relationship value", inr(d_val), "incl. expected attrition"),
        ("High-attrition customers", f"{r['high_risk_scn']:,}", f"{r['high_risk_scn'] - r['high_risk_base']:+,} vs baseline"),
    ])
    st.write("")
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        section("Impact by segment (₹ Cr)")
        seg = r["by_segment"].copy()
        long = pd.concat([pd.DataFrame({"segment": seg["segment"], "metric": m, "value": seg[c] / 1e7})
                          for m, c in [("Deposits", "deposits_change"), ("AUM", "aum_change"),
                                       ("Revenue 3m", "revenue_change")]])
        charts.grouped(long, "segment", "metric", "value", fmt=",.2f",
                       colors=(charts.ACCENT, charts.PURPLE, charts.AMBER))
    with b, st.container(border=True):
        section("Where the money goes")
        flows = pd.DataFrame({"driver": ["Competitor leakage", "Fund redemptions", "Net deposit change", "Net AUM change"],
                              "value": [-r["leakage"] / 1e7, -r["redemptions"] / 1e7, d_dep / 1e7, d_aum / 1e7]})
        charts.bars(flows, "driver", "value", fmt=",.2f")
        st.caption("₹ Cr over 3 months. Redemptions partly land back in CASA, so deposits can rise in a crash.")

    with st.container(border=True):
        section("Most impacted customers · with Agent 2's best action")
        worst = r["detail"].head(12)
        rows = []
        for x in worst.to_dict("records"):
            best = nba.recommend(t[t["customer_id"] == x["customer_id"]], sc, state.scorer(), top=1)[0]
            rows.append({"customer_id": x["customer_id"], "name": x["name"], "segment": x["segment"],
                         "value change": inr(x["value_change"]),
                         "attrition": f"{x['attrition_prob_base']:.0%} → {x['attrition_prob_scn']:.0%}",
                         "deposits change": inr(x["deposits_scn"] - x["deposits_base"]),
                         "AUM change": inr(x["aum_scn"] - x["aum_base"]),
                         "best action": best["action"], "action value": inr(best["net_value"])})
        view = pd.DataFrame(rows)
        sel = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row")
        picked = sel.selection.rows if sel and sel.selection else []
        if picked:
            state.open_customer(view.iloc[picked[0]]["customer_id"])
        st.caption("Select a row to open the customer's twin.")

    with st.container(border=True):
        section("Compare all preset scenarios · whole book")
        allr = []
        for n, s in PRESETS.items():
            if n == "Baseline":
                continue
            pi = portfolio_impact(t, s)
            allr.append({"scenario": n, "deposits ₹Cr": (pi["deposits_scn"] - pi["deposits_base"]) / 1e7,
                         "AUM ₹Cr": (pi["aum_scn"] - pi["aum_base"]) / 1e7,
                         "revenue 3m ₹L": (pi["revenue_scn"] - pi["revenue_base"]) / 1e5,
                         "value ₹Cr": (pi["value_scn"] - pi["value_base"]) / 1e7,
                         "extra high-risk": pi["high_risk_scn"] - pi["high_risk_base"]})
        comp = pd.DataFrame(allr).sort_values("value ₹Cr")
        st.dataframe(comp.round(2), hide_index=True, width="stretch")
        charts.bars(comp, "scenario", "value ₹Cr", height=280, fmt=",.2f")

# =============================== one customer ===============================
else:
    row = t[t["customer_id"] == cid]
    rr = row.iloc[0]
    best_all = nba.recommend(row, sc, state.scorer())
    best = best_all[0]
    lev = None
    if best["code"] != "NO_ACTION":
        acts = {a.code: a for a in nba.ACTIONS}
        x = acts.get(best["code"])
        if x is None:
            x = nba._cross_sell_action(rr.to_dict(), sc, state.scorer())
        lev = x.levers(rr.to_dict(), sc) if x else None
    c = compare(row, sc, lev).iloc[0]

    st.markdown(f"#### {esc(rr['name'])} · {cid} · {rr['segment']}")
    kpi_row([
        ("Deposits · 3m", inr(c["deposits_scn"]), f"baseline {inr(c['deposits_base'])}"),
        ("AUM · 3m", inr(c["aum_scn"]) if rr["aum_current"] else "—", f"baseline {inr(c['aum_base'])}"),
        ("Attrition risk", f"{c['attrition_prob_scn']:.0%}", f"baseline {c['attrition_prob_base']:.0%}"),
        ("Revenue · 3m", inr(c["revenue_3m_scn"]), f"baseline {inr(c['revenue_3m_base'])}"),
        ("Relationship value", inr(c["value_scn"]), f"{inr(c['value_scn'] - c['value_base'])} vs baseline"),
    ])
    st.write("")
    a, b = st.columns([3, 2], gap="large")
    with a, st.container(border=True):
        section("Outcome comparison · baseline vs scenario vs scenario + best action (₹ L)")
        cols = [("Deposits", "deposits"), ("AUM", "aum"), ("Revenue 3m ×10", "revenue_3m"), ("Value", "value")]
        long = []
        for lab, k in cols:
            mult = 10 if "×10" in lab else 1
            long += [{"metric": lab, "case": "Baseline", "value": c[f"{k}_base"] * mult / 1e5},
                     {"metric": lab, "case": "Scenario", "value": c[f"{k}_scn"] * mult / 1e5}]
            if lev is not None:
                long.append({"metric": lab, "case": "Scenario + best action", "value": c[f"{k}_nba"] * mult / 1e5})
        charts.grouped(pd.DataFrame(long), "metric", "case", "value", fmt=",.2f")
    with b, st.container(border=True):
        section("Uncertainty · 500 Monte Carlo paths")
        mc = monte_carlo(row, sc, n=500)
        charts.histogram(mc["samples"]["value"], "Relationship value outcomes", height=180)
        st.markdown(f"- Churn in simulation: **{mc['churn_probability']:.0%}**\n"
                    f"- Deposits P10 / P50 / P90: **{inr(mc['deposits']['p10'])} / {inr(mc['deposits']['p50'])} / "
                    f"{inr(mc['deposits']['p90'])}**\n"
                    + (f"- AUM P10 / P90: **{inr(mc['aum']['p10'])} / {inr(mc['aum']['p90'])}**" if rr["aum_current"] else ""))

    with st.container(border=True):
        section("Next best actions · ranked by expected net value")
        st.dataframe(pd.DataFrame([{
            "action": d["action"], "net value": inr(d["net_value"]), "bank value": inr(d.get("bank_value", 0)),
            "customer wealth gain": inr(d.get("customer_wealth_gain", 0)), "cost": inr(d["cost"]),
            "ROI": f"{d['roi_multiple']}x" if d.get("roi_multiple") else "—",
            "attrition": f"{d['attrition_before']:.0%} → {d['attrition_after']:.0%}",
            "deposits Δ": inr(d["deposits_delta"]), "AUM Δ": inr(d["aum_delta"]), "why": d["why"]} for d in best_all]),
            hide_index=True, width="stretch")

    with st.container(border=True):
        section("This customer under every preset scenario")
        res = []
        for n, s in PRESETS.items():
            o = simulate(row, s).iloc[0]
            res.append({"scenario": n, "deposits": o["deposits"] / 1e5, "AUM": o["aum"] / 1e5,
                        "attrition": o["attrition_prob"], "revenue 3m": o["revenue_3m"], "value ₹L": o["value"] / 1e5})
        dfp = pd.DataFrame(res)
        st.dataframe(dfp, hide_index=True, width="stretch", column_config={
            "deposits": st.column_config.NumberColumn("deposits ₹L", format="%.2f"),
            "AUM": st.column_config.NumberColumn("AUM ₹L", format="%.2f"),
            "attrition": st.column_config.ProgressColumn("attrition", min_value=0, max_value=1, format="%.2f"),
            "revenue 3m": st.column_config.NumberColumn("revenue 3m ₹", format="%.0f"),
            "value ₹L": st.column_config.NumberColumn("value ₹L", format="%.2f")})
    if st.button(f"Open {rr['name']}'s twin", icon=":material/person_search:"):
        state.open_customer(cid)
