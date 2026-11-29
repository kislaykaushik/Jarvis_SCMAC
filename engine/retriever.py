"""Retrieval layer: exact SQL look-ups by customer ID (no embeddings, no vector DB)."""
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

import config
from engine.formatting import inr, pct

PRODUCT_LABELS = {"CC": "Rewards Credit Card", "PREMIUM_CC": "Premium Credit Card", "PERSONAL_LOAN": "Personal Loan",
                  "HOME_LOAN": "Home Loan", "CAR_LOAN": "Car Loan", "MF_SIP": "Mutual Fund SIP",
                  "HEALTH_INS": "Health/Term Insurance", "RD": "Recurring Deposit", "PRIORITY": "Priority Banking"}


@dataclass
class CustomerContext:
    customer_id: str
    profile: Dict            # customers row (name etc.)
    features: Dict           # customer_360 row
    products_held: List[Dict]
    term_deposits: List[Dict]
    spend_90d: List[Dict]    # category totals, last 3 calendar months
    monthly_spend: pd.DataFrame = field(repr=False)  # month x category, last 6 months
    fact_sheet: str = ""


class Retriever:
    def __init__(self, db_path=config.DB_PATH):
        self.db_path = str(db_path)

    def _q(self, sql: str, params=()) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as con:
            return pd.read_sql_query(sql, con, params=params)

    # ---- look-ups --------------------------------------------------------
    def search(self, text: str, limit: int = 20) -> pd.DataFrame:
        text = (text or "").strip()
        like = f"%{text}%"
        return self._q("SELECT customer_id, name, age, city, segment FROM customers "
                       "WHERE customer_id LIKE ? OR name LIKE ? ORDER BY customer_id LIMIT ?", (like, like, limit))

    def demo_customers(self, per_persona: int = 3) -> pd.DataFrame:
        """A few customers of each planted persona, for demos."""
        return self._q("""SELECT customer_id, name, persona FROM (
                            SELECT customer_id, name, persona,
                                   ROW_NUMBER() OVER (PARTITION BY persona ORDER BY customer_id) rn
                            FROM customers) WHERE rn <= ? ORDER BY persona, customer_id""", (per_persona,))

    def all_customer_ids(self) -> List[str]:
        return self._q("SELECT customer_id FROM customers ORDER BY customer_id")["customer_id"].tolist()

    def get_context(self, customer_id: str) -> Optional[CustomerContext]:
        prof = self._q("SELECT * FROM customers WHERE customer_id = ?", (customer_id,))
        if prof.empty:
            return None
        feats = self._q("SELECT * FROM customer_360 WHERE customer_id = ?", (customer_id,)).iloc[0].to_dict()
        held = self._q("SELECT product_code, open_date, limit_or_amount FROM products_held WHERE customer_id = ?",
                       (customer_id,)).to_dict("records")
        tds = self._q("SELECT td_id, principal, rate, tenure_months, maturity_date FROM term_deposits "
                      "WHERE customer_id = ? AND maturity_date >= ? ORDER BY maturity_date",
                      (customer_id, str(config.REF_DATE))).to_dict("records")
        acc = """SELECT account_id FROM casa_accounts WHERE customer_id = ?"""
        start90 = str((pd.Timestamp(config.REF_DATE) - pd.DateOffset(months=3)).date())  # last 3 calendar months
        spend = self._q(f"""SELECT mcc_category AS category, ROUND(SUM(amount)) AS total, COUNT(*) AS txns
                            FROM transactions WHERE account_id IN ({acc}) AND dr_cr = 'DR' AND date >= ?
                            GROUP BY mcc_category ORDER BY total DESC""", (customer_id, start90)).to_dict("records")
        start6 = str((pd.Timestamp(config.REF_DATE) - pd.DateOffset(months=6)).date())
        monthly = self._q(f"""SELECT substr(date, 1, 7) AS month, mcc_category AS category, SUM(amount) AS amount
                              FROM transactions WHERE account_id IN ({acc}) AND dr_cr = 'DR' AND date >= ?
                              GROUP BY month, category""", (customer_id, start6))
        monthly = monthly.pivot_table(index="month", columns="category", values="amount", fill_value=0)
        ctx = CustomerContext(customer_id, prof.iloc[0].to_dict(), feats, held, tds, spend, monthly)
        ctx.fact_sheet = build_fact_sheet(ctx)
        return ctx


def build_fact_sheet(ctx: CustomerContext) -> str:
    """Serialise the customer context into a compact, LLM-readable fact sheet (~300 words).
    Every number the LLM may cite must appear here."""
    f, p = ctx.features, ctx.profile
    held = ", ".join(PRODUCT_LABELS.get(h["product_code"], h["product_code"]) for h in ctx.products_held) or "none"
    tds = "; ".join(f"{inr(t['principal'])} at {t['rate']}% maturing {t['maturity_date']}" for t in ctx.term_deposits) or "none"
    top_spend = ", ".join(f"{s['category']} {inr(s['total'] / 3)}/month" for s in ctx.spend_90d[:8]) or "none"
    life = str(f["life_event"]).replace("_", " ")
    lines = [
        f"Customer {ctx.customer_id} ({p['name']})",
        f"- Profile: age {int(f['age'])}, {p['gender']}, {f['marital_status']}, {int(f['dependants'])} dependant(s), "
        f"{p['occupation']} ({f['employer_type']}), {p['city']} (tier {int(f['city_tier'])}), segment {f['segment']}, "
        f"customer for {int(f['tenure_years'])} years, KYC {f['kyc_status']}.",
        f"- Income: declared {inr(f['monthly_income'])}/month. "
        + (f"Salary credit {inr(f['salary_amount'])}/month, change vs earlier months {pct('salary_growth_pct', f['salary_growth_pct'])}. "
           if f["salary_credit_flag"] else "No regular salary credit. ")
        + f"Average monthly inflow (last 3 months) {inr(f['monthly_inflow'])}.",
        f"- Balances: CASA current {inr(f['casa_balance'])}, 3-month average {inr(f['amb_3m'])}, 12-month average "
        f"{inr(f['amb_12m'])}, balance trend {pct('balance_trend_pct', f['balance_trend_pct'])} (last 3 vs prior 3 months), "
        f"idle balance {inr(f['idle_balance'])}.",
        f"- Term deposits: {int(f['td_count'])} active, total {inr(f['td_total'])}"
        + (f", nearest maturity in {int(f['days_to_td_maturity'])} days ({inr(f['td_maturing_amount'])})" if f["td_count"] else "")
        + f". Details: {tds}. Total relationship value {inr(f['total_relationship_value'])}.",
        f"- Spending (last 3 months, monthly average): total {inr(f['total_monthly_debit'])}/month; {top_spend}.",
        f"- Spend trend: total {pct('spend_trend_pct', f['spend_trend_pct'])}, travel "
        f"{pct('spend_trend_travel_pct', f['spend_trend_travel_pct'])} vs prior 3 months. Savings rate "
        f"{pct('savings_rate', f['savings_rate'])} of inflow. Largest single debit {inr(f['max_single_debit'])}.",
        f"- Products held: {held}.",
        f"- External/bureau: CIBIL {int(f['cibil_score'])}, FOIR {pct('foir', f['foir'])}, "
        f"{int(f['existing_loans_outside'])} loan(s) with other lenders, owns property: {'yes' if f['property_owner'] else 'no'}, "
        f"risk profile {f['risk_profile']}, recent life event: {life}, auto-purchase intent: "
        f"{'yes' if f['auto_intent_flag'] else 'no'}, digital engagement {int(f['digital_engagement_score'])}/100 "
        f"({int(f['app_logins_30d'])} app logins in 30 days).",
    ]
    return "\n".join(lines)
