"""Portfolio-level scoring: every customer x every product (powers Lead Finder, Overview and the Copilot)."""
import sqlite3
from typing import Dict, List

import pandas as pd

import config
from engine.scorer import Scorer

OPPORTUNITY_SCORE = 60   # score at/above which a customer-product pair counts as an opportunity


def load_features(db_path=config.DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(str(db_path)) as con:
        return pd.read_sql_query(
            "SELECT f.*, c.name FROM customer_360 f JOIN customers c USING (customer_id)", con)


def score_portfolio(features: pd.DataFrame, scorer: Scorer = None) -> pd.DataFrame:
    """One row per (customer, eligible product with >=1 matched signal), with rank within the customer."""
    scorer = scorer or Scorer()
    rows: List[Dict] = []
    for f in features.to_dict("records"):
        for s in scorer.score_all(f):
            if s.eligible and s.reasons:
                rows.append({"customer_id": f["customer_id"], "name": f["name"], "age": int(f["age"]),
                             "city": f["city"], "city_tier": int(f["city_tier"]), "segment": f["segment"],
                             "monthly_income": f["monthly_income"], "product_code": s.code, "product_name": s.name,
                             "category": s.product["category"], "score": s.score, "top_reason": s.reasons[0],
                             "reasons": "; ".join(s.reasons)})
    df = pd.DataFrame(rows)
    df["rank"] = df.groupby("customer_id")["score"].rank(ascending=False, method="first").astype(int)
    return df


def find_leads(portfolio: pd.DataFrame, product_code: str, city: str = "", segment: str = "",
               min_score: int = OPPORTUNITY_SCORE, top_only: bool = False, limit: int = 50) -> pd.DataFrame:
    df = portfolio[(portfolio["product_code"] == product_code) & (portfolio["score"] >= min_score)]
    if city:
        df = df[df["city"].str.lower() == city.lower()]
    if segment:
        df = df[df["segment"].str.lower() == segment.lower()]
    if top_only:
        df = df[df["rank"] == 1]
    return df.sort_values(["score", "monthly_income"], ascending=False).head(limit)


def summary(portfolio: pd.DataFrame, n_customers: int) -> Dict:
    opp = portfolio[portfolio["score"] >= OPPORTUNITY_SCORE]
    by_product = (opp.groupby("product_name").agg(opportunities=("customer_id", "count"),
                                                  avg_score=("score", "mean"),
                                                  as_top_pick=("rank", lambda r: int((r == 1).sum())))
                  .sort_values("opportunities", ascending=False).round(1))
    return {"customers": int(n_customers),
            "opportunities": int(len(opp)),
            "customers_with_opportunity": int(opp["customer_id"].nunique()),
            "avg_opportunities_per_customer": round(len(opp) / max(1, n_customers), 2),
            "by_product": by_product}
