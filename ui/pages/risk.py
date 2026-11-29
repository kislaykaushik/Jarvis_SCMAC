"""Risk Radar (Agent 1): who is about to leave, whose wealth is eroding, where deposits are draining,
and where the growth is - ranked and explainable."""
import pandas as pd
import streamlit as st

from engine.formatting import inr
from ui import state
from ui.theme import hero, kpi_row, section

hero("Risk Radar", "Prevent attrition, AUM erosion and revenue leakage",
     "Agent 1 ranks every customer by predicted risk and value at stake - with the reasons.")

e = state.engine()
t = e.table
segment = st.segmented_control("Segment", ["All", "HNI", "Affluent", "Mass Affluent", "Mass"], default="All",
                               key="risk_seg") or "All"
tt = t if segment == "All" else t[t["segment"] == segment]

kpi_row([
    ("High attrition risk", f"{int((tt['attrition_band'] == 'High').sum()):,}",
     f"{int((tt['attrition_band'] == 'Medium').sum()):,} medium"),
    ("Value at risk", inr(tt["value_at_risk"].sum()), "probability × 3-year profit"),
    ("AUM eroding", f"{int(tt['risk_flags'].map(lambda x: 'AUM erosion' in x).sum()):,}",
     inr((tt["aum_f3"] - tt["aum_current"]).clip(upper=0).sum()) + " forecast loss"),
    ("Deposit outflow alerts", f"{int(tt['risk_flags'].map(lambda x: 'Deposit outflow' in x).sum()):,}",
     "CASA forecast ≤ -25% in 3m"),
    ("Salary moved away", f"{int(tt['salary_stopped_flag'].sum()):,}", "payroll credits stopped"),
])
st.write("")


def table(df: pd.DataFrame, cols, config, key):
    sel = st.dataframe(df[cols], hide_index=True, width="stretch", height=430, on_select="rerun",
                       selection_mode="single-row", column_config=config, key=key)
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        state.open_customer(df.iloc[rows[0]]["customer_id"])


prob = st.column_config.ProgressColumn("Attrition", min_value=0, max_value=1, format="%.0f%%")
tabs = st.tabs([":material/person_remove: Attrition", ":material/trending_down: AUM erosion",
                ":material/account_balance: Deposit outflow", ":material/rocket_launch: Growth", ":material/model_training: Model card"])
with tabs[0]:
    d = tt.sort_values("value_at_risk", ascending=False).head(100).copy()
    d["attrition_pct"] = d["attrition_prob"] * 100
    d["VaR"], d["profit"] = d["value_at_risk"].map(inr), d["annual_profit"].map(inr)
    d["why"] = d["customer_id"].map(lambda c: ", ".join(x["factor"] for x in e.drivers(c, 3) if x["impact"] > 0))
    table(d, ["customer_id", "name", "segment", "attrition_pct", "VaR", "profit", "why", "risk_flags"],
          {"attrition_pct": st.column_config.ProgressColumn("Attrition", min_value=0, max_value=100, format="%.0f%%"),
           "VaR": "Value at risk", "why": "Top drivers", "risk_flags": "Flags"}, "t_attr")
with tabs[1]:
    d = tt[tt["aum_current"] > 0].sort_values("aum_change_3m_fc_pct").head(100).copy()
    d["AUM now"], d["AUM 3m"] = d["aum_current"].map(inr), d["aum_f3"].map(inr)
    table(d, ["customer_id", "name", "segment", "AUM now", "AUM 3m", "aum_change_3m_fc_pct", "aum_change_3m_pct",
              "risk_profile", "attrition_prob"],
          {"aum_change_3m_fc_pct": st.column_config.NumberColumn("Forecast 3m", format="%+.1f%%"),
           "aum_change_3m_pct": st.column_config.NumberColumn("Last 3m", format="%+.1f%%"), "attrition_prob": prob},
          "t_aum")
with tabs[2]:
    d = tt.sort_values("balance_change_3m_fc_pct").head(100).copy()
    d["CASA now"], d["CASA 3m"], d["net flow 3m"] = d["casa_balance"].map(inr), d["balance_f3"].map(inr), d["net_flow_f3m"].map(inr)
    table(d, ["customer_id", "name", "segment", "CASA now", "CASA 3m", "balance_change_3m_fc_pct", "net flow 3m",
              "attrition_prob"],
          {"balance_change_3m_fc_pct": st.column_config.NumberColumn("Forecast 3m", format="%+.1f%%"), "attrition_prob": prob},
          "t_dep")
with tabs[3]:
    d = tt[tt["opportunity_flags"].map(len) > 0].sort_values(["cross_sell_score", "annual_profit"], ascending=False).head(100).copy()
    d["TRV"] = d["total_relationship_value"].map(inr)
    table(d, ["customer_id", "name", "segment", "cross_sell_score", "top_product", "TRV", "opportunity_flags"],
          {"cross_sell_score": st.column_config.ProgressColumn("Cross-sell", min_value=0, max_value=100, format="%d"),
           "opportunity_flags": "Opportunities"}, "t_grow")
with tabs[4]:
    card = e.model.card()
    a, b = st.columns([2, 3], gap="large")
    with a, st.container(border=True):
        section("Attrition model")
        st.markdown(f"- **Algorithm:** {card['model']}\n- **Target:** {card['target']}\n"
                    f"- **Holdout AUC:** {card['holdout_auc']}\n- **Base churn rate:** {card['base_churn_rate']:.1%}\n"
                    f"- **Training rows:** {card['training_rows']:,}")
        st.caption("Explainability: each prediction is decomposed into per-feature contributions (coefficient × "
                   "standardised value), shown on every Customer Twin.")
    with b, st.container(border=True):
        section("Global drivers (standardised weights)")
        from ui import charts
        charts.drivers([{"factor": x["feature"], "impact": x["weight"], "value": 0,
                         "direction": "raises risk" if x["weight"] > 0 else "lowers risk"} for x in card["top_drivers"]],
                       height=260)
st.caption("Select any row to open that customer's twin.")
