"""Lead Finder: choose a product, get the best customers to approach (portfolio-wide rule scores)."""
import streamlit as st

from engine.formatting import inr
from engine.portfolio import find_leads
from ui import state
from ui.theme import hero, kpi_row

pf, feats = state.portfolio()
cat = state.scorer().catalogue

hero("Lead Finder", "Who should I call today?",
     "Pick a product and filters; customers are ranked by propensity score with the reason to call.")

with st.container(border=True):
    c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
    names = {p["code"]: p["name"] for p in cat}
    product = c1.selectbox("Product", list(names), format_func=names.get)
    city = c2.selectbox("City", ["All"] + sorted(pf["city"].unique()))
    segment = c3.selectbox("Segment", ["All", "Mass", "Mass Affluent", "Affluent", "HNI"])
    min_score = c4.slider("Min score", 0, 100, 60, step=5)
    top_only = st.toggle("Only where this is the customer's #1 product", value=False)

leads = find_leads(pf, product, "" if city == "All" else city, "" if segment == "All" else segment,
                   min_score, top_only, limit=500)
kpi_row([
    ("Leads", f"{len(leads):,}", names[product]),
    ("Avg score", f"{leads['score'].mean():.0f}" if len(leads) else "—", f"min {min_score}"),
    ("Top pick for", f"{int((leads['rank'] == 1).sum()):,}" if len(leads) else "—", "customers rank it #1"),
    ("Combined monthly income", inr(leads["monthly_income"].sum()) if len(leads) else "—", "of these leads"),
])
st.write("")

if leads.empty:
    st.info("No customers match. Lower the minimum score or widen the filters.", icon=":material/filter_alt_off:")
    st.stop()

view = leads.assign(income=leads["monthly_income"].map(inr))[
    ["customer_id", "name", "age", "city", "segment", "income", "score", "rank", "top_reason", "reasons"]]
with st.container(border=True):
    top = st.columns([4, 1])
    top[0].caption("Select a row to open the customer · all reasons are in the last column")
    top[1].download_button("Export CSV", view.to_csv(index=False).encode("utf-8"), f"leads_{product}.csv",
                           "text/csv", icon=":material/download:", width="stretch")
    sel = st.dataframe(view, hide_index=True, width="stretch", height=520, on_select="rerun",
                       selection_mode="single-row",
                       column_config={"customer_id": "ID", "name": "Customer", "income": "Income / month",
                                      "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100,
                                                                               format="%d"),
                                      "rank": st.column_config.NumberColumn("Rank for customer", format="#%d"),
                                      "top_reason": "Reason to call", "reasons": "All signals"})
rows = sel.selection.rows if sel and sel.selection else []
if rows:
    r = view.iloc[rows[0]]
    a, b, _ = st.columns([1, 1, 3])
    if a.button(f"Open {r['name']}", icon=":material/person_search:", type="primary", width="stretch"):
        state.open_customer(r["customer_id"])
    if b.button("Draft outreach", icon=":material/edit_note:", width="stretch"):
        state.open_outreach(r["customer_id"], product)
