"""Agent 1 - Customer Intelligence engine.

Builds the analytical layer of the customer digital twin for every customer:
  * predictive scores: attrition probability (ML, explainable), cross-sell propensity, engagement,
    AUM outlook, deposit outlook, profitability, credit stress, relationship health
  * 3-month forecasts with 80% bands: CASA balance, AUM, inflows, outflows, revenue
  * risk & opportunity flags and product needs
Everything is computed for the whole book at load time (vectorised), so the UI and the agents can
query any customer or segment instantly. The LLM agents explain and act on these numbers; they never
make them up.
"""
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config
from engine.forecast import damped_trend, pct_change
from engine.formatting import inr
from engine.scorer import Scorer

HORIZON = 3

# attrition model inputs -> readable names (used for explanations)
ATTRITION_FEATURES = {
    "salary_stopped_flag": "Salary credits stopped",
    "balance_trend_pct": "Balance trend (3m)",
    "complaints_90d": "Complaints in last 90 days",
    "login_drop_pct": "App login change (30d)",
    "competitor_offer_flag": "Exposed to competitor offer",
    "td_premature_flag": "Broke a TD early",
    "tenure_years": "Relationship tenure",
    "product_count": "Products held",
    "aum_change_3m_pct": "AUM change (3m)",
    "spend_trend_pct": "Spend trend (3m)",
    "digital_engagement_score": "Digital engagement",
    "age": "Age",
}


@dataclass
class AttritionModel:
    model: LogisticRegression
    scaler: StandardScaler
    features: List[str]
    auc: float
    base_rate: float
    n_train: int

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(X[self.features].astype(float)))[:, 1]

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Per-feature contribution to the log-odds (coef x standardised value): positive = raises risk."""
        return self.scaler.transform(X[self.features].astype(float)) * self.model.coef_[0][None, :]

    def card(self) -> Dict:
        coefs = sorted(zip(self.features, self.model.coef_[0]), key=lambda t: -abs(t[1]))
        return {"model": "Logistic regression (standardised features, balanced classes)",
                "target": "Churned within the next 3 months (historical cohorts)",
                "holdout_auc": round(self.auc, 3), "base_churn_rate": round(self.base_rate, 3),
                "training_rows": self.n_train,
                "top_drivers": [{"feature": ATTRITION_FEATURES[f], "weight": round(float(c), 2)} for f, c in coefs[:8]]}


def train_attrition(features: pd.DataFrame, labels: pd.Series) -> AttritionModel:
    cols = list(ATTRITION_FEATURES)
    X, y = features[cols].astype(float), labels.astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=config.SEED, stratify=y)
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5).fit(sc.transform(Xtr), ytr)
    auc = roc_auc_score(yte, m.predict_proba(sc.transform(Xte))[:, 1])
    sc = StandardScaler().fit(X)                       # refit on all data for scoring
    m = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5).fit(sc.transform(X), y)
    # balanced weights inflate probabilities; recalibrate intercept to the true base rate
    p = m.predict_proba(sc.transform(X))[:, 1]
    shift = np.log(y.mean() / (1 - y.mean())) - np.log(p.mean() / (1 - p.mean()))
    m.intercept_ = m.intercept_ + shift
    return AttritionModel(m, sc, cols, float(auc), float(y.mean()), len(X))


def _matrix(df: pd.DataFrame, index: List[str], value: str, months: List[str]) -> np.ndarray:
    return df.pivot_table(index="customer_id", columns="month", values=value, aggfunc="sum") \
             .reindex(index=index, columns=months).fillna(0).to_numpy()


def band(p: float) -> str:
    return "High" if p >= 0.5 else "Medium" if p >= 0.2 else "Low"


@dataclass
class IntelligenceEngine:
    db_path: str = str(config.DB_PATH)
    scorer: Scorer = field(default_factory=Scorer)

    def __post_init__(self):
        con = sqlite3.connect(self.db_path)
        q = lambda s: pd.read_sql_query(s, con)  # noqa: E731
        f = q("SELECT f.*, c.name FROM customer_360 f JOIN customers c USING (customer_id) "
              "ORDER BY customer_id")
        labels = q("SELECT customer_id, churned_next_3m FROM outcomes").set_index("customer_id")["churned_next_3m"]
        bal = q("SELECT c.customer_id, b.month, b.avg_balance FROM balance_history b "
                "JOIN casa_accounts c USING (account_id)")
        aum = q("SELECT customer_id, month, aum FROM investments")
        flows = q("SELECT customer_id, month, inflow, outflow FROM monthly_flows")
        self.macro = q("SELECT * FROM macro_indicators ORDER BY month")
        con.close()

        ids = f["customer_id"].tolist()
        self.months = sorted(bal["month"].unique())
        self.series = {"balance": _matrix(bal, ids, "avg_balance", self.months),
                       "aum": _matrix(aum, ids, "aum", self.months),
                       "inflow": _matrix(flows, ids, "inflow", self.months),
                       "outflow": _matrix(flows, ids, "outflow", self.months)}
        self.fc = {k: damped_trend(v, HORIZON) for k, v in self.series.items()}
        self.model = train_attrition(f, f["customer_id"].map(labels))
        self.idx = {c: i for i, c in enumerate(ids)}
        self.table = self._score(f)

    # ---- vectorised scoring of the whole book --------------------------------
    def _score(self, f: pd.DataFrame) -> pd.DataFrame:
        t = f.copy()
        t["attrition_prob"] = self.model.predict(t).round(3)
        t["attrition_band"] = t["attrition_prob"].map(band)

        for k in ("balance", "aum", "inflow", "outflow"):
            fc = self.fc[k]
            t[f"{k}_f3"] = fc.mean[:, -1].round(0)
            t[f"{k}_f3_lo"], t[f"{k}_f3_hi"] = fc.lo[:, -1].round(0), fc.hi[:, -1].round(0)
        last_bal = self.series["balance"][:, -1]
        t["balance_change_3m_fc_pct"] = pct_change(last_bal, t["balance_f3"].to_numpy())
        t["aum_change_3m_fc_pct"] = pct_change(self.series["aum"][:, -1], t["aum_f3"].to_numpy())
        t["net_flow_f3m"] = (self.fc["inflow"].mean.sum(1) - self.fc["outflow"].mean.sum(1)).round(0)

        # projected 3-month revenue from forecast balances (non-balance revenue held flat)
        bal_rev = t["casa_balance"] * 0.030 / 12 + t["aum_current"] * 0.0075 / 12
        other = (t["monthly_revenue"] - bal_rev).clip(lower=0)
        t["revenue_f3m"] = ((t["balance_f3"] * 0.030 / 12 + t["aum_f3"] * 0.0075 / 12 + other) * 3
                            + t["td_total"] * 0.015 / 4).round(0)

        # cross-sell propensity: best eligible product score (rules engine)
        best_score, best_prod = [], []
        for row in t.to_dict("records"):
            sl = self.scorer.shortlist(row, k=1)
            best_score.append(sl[0].score if sl else 0)
            best_prod.append(sl[0].name if sl else "")
        t["cross_sell_score"], t["top_product"] = best_score, best_prod

        t["engagement_score"] = (0.55 * t["digital_engagement_score"]
                                 + 25 * (1 + t["login_drop_pct"].clip(-100, 50) / 100).clip(0, 1.2)
                                 + 4 * t["product_count"].clip(0, 5) - 6 * t["complaints_90d"]).clip(0, 100).round(0)
        t["credit_stress"] = ((t["cibil_score"] < 660) | (t["foir"] >= 0.55)).astype(int)
        t["profit_percentile"] = (t["annual_profit"].rank(pct=True) * 100).round(0)
        t["clv_3y"] = (t["annual_profit"].clip(lower=0) * 3).round(0)
        t["value_at_risk"] = (t["attrition_prob"] * t["clv_3y"]).round(0)
        t["health_score"] = (100 * (1 - t["attrition_prob"]) * 0.45 + t["engagement_score"] * 0.25
                             + t["profit_percentile"] * 0.15
                             + (50 + t["balance_change_3m_fc_pct"].clip(-50, 50)) * 0.15).round(0)
        t["risk_flags"] = [self._risk_flags(r) for r in t.to_dict("records")]
        t["opportunity_flags"] = [self._opp_flags(r) for r in t.to_dict("records")]
        return t

    @staticmethod
    def _risk_flags(r: Dict) -> List[str]:
        out = []
        if r["attrition_prob"] >= 0.5:
            out.append("High attrition risk")
        if r["salary_stopped_flag"]:
            out.append("Salary moved away")
        if r["aum_current"] > 0 and (r["aum_change_3m_fc_pct"] <= -8 or r["aum_change_3m_pct"] <= -10):
            out.append("AUM erosion")
        if r["balance_change_3m_fc_pct"] <= -25:
            out.append("Deposit outflow")
        if r["credit_stress"]:
            out.append("Credit stress")
        if r["td_count"] and r["days_to_td_maturity"] <= 30:
            out.append("TD maturing - leakage risk")
        if r["complaints_90d"] >= 2:
            out.append("Service complaints")
        return out

    @staticmethod
    def _opp_flags(r: Dict) -> List[str]:
        out = []
        if r["cross_sell_score"] >= 70:
            out.append(f"Cross-sell: {r['top_product']}")
        if r["idle_balance"] >= 300000 and r["risk_profile"] != "conservative":
            out.append("Idle cash to invest")
        if r["aum_current"] > 0 and r["aum_change_3m_fc_pct"] >= 5:
            out.append("Wealth growing")
        if r["salary_growth_pct"] >= 15:
            out.append("Income rising")
        if r["total_relationship_value"] >= 2500000 and not r["is_priority"]:
            out.append("Priority banking upgrade")
        return out

    # ---- customer-level views -----------------------------------------------
    def row(self, cid: str) -> Optional[Dict]:
        i = self.idx.get(cid)
        return None if i is None else self.table.iloc[i].to_dict()

    def drivers(self, cid: str, k: int = 5) -> List[Dict]:
        i = self.idx[cid]
        contrib = self.model.contributions(self.table.iloc[[i]])[0]
        vals = self.table.iloc[i]
        order = np.argsort(-np.abs(contrib))[:k]
        return [{"factor": ATTRITION_FEATURES[self.model.features[j]], "value": float(vals[self.model.features[j]]),
                 "impact": round(float(contrib[j]), 2),
                 "direction": "raises risk" if contrib[j] > 0 else "lowers risk"} for j in order]

    def forecast_frame(self, cid: str, kind: str) -> pd.DataFrame:
        """History + forecast with band, ready to chart (columns: month, actual, forecast, lo, hi)."""
        i = self.idx[cid]
        hist = self.series[kind][i]
        fc = self.fc[kind]
        fut = pd.period_range(pd.Period(self.months[-1], "M") + 1, periods=HORIZON, freq="M").strftime("%Y-%m")
        h = pd.DataFrame({"month": self.months, "actual": hist})
        last = pd.DataFrame({"month": [self.months[-1]], "forecast": [hist[-1]], "lo": [hist[-1]], "hi": [hist[-1]]})
        f = pd.DataFrame({"month": fut, "forecast": fc.mean[i], "lo": fc.lo[i], "hi": fc.hi[i]})
        return pd.concat([h, last, f], ignore_index=True).groupby("month", as_index=False).first()

    def report(self, cid: str) -> Optional[Dict]:
        """Everything Agent 1 knows about one customer, JSON-safe."""
        r = self.row(cid)
        if r is None:
            return None
        fc = {}
        for k in ("balance", "aum", "inflow", "outflow"):
            i = self.idx[cid]
            fc[k] = {"last_actual": round(float(self.series[k][i, -1])),
                     "forecast_3m": [round(float(v)) for v in self.fc[k].mean[i]],
                     "band_80pct_month3": [round(float(self.fc[k].lo[i, -1])), round(float(self.fc[k].hi[i, -1]))]}
        return {
            "customer_id": cid, "name": r["name"], "segment": r["segment"], "age": int(r["age"]),
            "scores": {
                "attrition_probability_3m": r["attrition_prob"], "attrition_band": r["attrition_band"],
                "cross_sell_score": int(r["cross_sell_score"]), "top_product": r["top_product"],
                "engagement_score": int(r["engagement_score"]), "health_score": int(r["health_score"]),
                "profit_percentile": int(r["profit_percentile"]), "credit_stress": bool(r["credit_stress"])},
            "financials": {
                "annual_profit": inr(r["annual_profit"]), "monthly_revenue": inr(r["monthly_revenue"]),
                "clv_3y": inr(r["clv_3y"]), "value_at_risk": inr(r["value_at_risk"]),
                "total_relationship_value": inr(r["total_relationship_value"]),
                "casa_balance": inr(r["casa_balance"]), "td_total": inr(r["td_total"]), "aum": inr(r["aum_current"])},
            "forecast_3m": {
                "casa_balance_change_pct": float(r["balance_change_3m_fc_pct"]),
                "aum_change_pct": float(r["aum_change_3m_fc_pct"]),
                "net_flow_next_3m": inr(r["net_flow_f3m"]), "revenue_next_3m": inr(r["revenue_f3m"]),
                "series": fc},
            "attrition_drivers": self.drivers(cid),
            "risk_flags": r["risk_flags"], "opportunity_flags": r["opportunity_flags"],
        }

    # ---- book-level views -----------------------------------------------------
    def kpis(self) -> Dict:
        t = self.table
        dep_now = (t["casa_balance"] + t["td_total"]).sum()
        dep_f = (t["balance_f3"] + t["td_total"]).sum()
        aum_now, aum_f = t["aum_current"].sum(), t["aum_f3"].sum()
        return {"customers": len(t), "deposits": dep_now, "deposits_f3": dep_f, "aum": aum_now, "aum_f3": aum_f,
                "annual_profit": t["annual_profit"].sum(), "revenue_f3m": t["revenue_f3m"].sum(),
                "high_attrition": int((t["attrition_band"] == "High").sum()),
                "value_at_risk": t["value_at_risk"].sum(),
                "aum_erosion": int(t["risk_flags"].map(lambda x: "AUM erosion" in x).sum()),
                "opportunities": int((t["cross_sell_score"] >= 70).sum())}

    def at_risk(self, kind: str = "attrition", segment: str = "", limit: int = 50) -> pd.DataFrame:
        t = self.table
        if segment:
            t = t[t["segment"].str.lower() == segment.lower()]
        if kind == "aum":
            t = t[t["aum_current"] > 0].sort_values("aum_change_3m_fc_pct")
        elif kind == "deposits":
            t = t.sort_values("balance_change_3m_fc_pct")
        else:
            t = t.sort_values("value_at_risk", ascending=False)
        return t.head(limit)
