"""Next Best Action optimiser (Agent 2's decision layer).

For a customer and a scenario, every candidate action is simulated on the digital twin and scored by
expected value over the no-action outcome:

    net_value = (bank value with action - bank value without) - cost + WEALTH_WEIGHT x customer wealth gain
    bank value = 3-month revenue + (1 - attrition probability) x annual profit x 2 years
    customer wealth gain = money moved from idle cash into investments x expected excess return x 2 years

The wealth term encodes the brief's dual goal (profitability AND customer wealth growth): moving idle
cash into funds can lower the bank's net interest income, but it is the right advice for the customer
and deepens the relationship. WEALTH_WEIGHT sets how much the bank values that.

Suitability rules run first (e.g. never push credit to a customer under credit stress), so the
optimiser only ranks actions a banker could defend. Every result carries its full breakdown.
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import pandas as pd

from engine.scorer import Scorer
from engine.twin import PRESETS, Levers, Scenario, simulate

WEALTH_WEIGHT = 0.15          # INR of bank value per INR of customer wealth created
EXCESS_RETURN = 0.04          # expected annual return of a diversified fund over a savings account
CREDIT = {"PREMIUM_CC", "STD_CC", "PERSONAL_LOAN", "HOME_LOAN", "CAR_LOAN"}
# rough monthly revenue a product adds once sold (INR) - used for cross-sell value
PRODUCT_REVENUE = {"PREMIUM_CC": 1500, "STD_CC": 300, "PERSONAL_LOAN": 2200, "HOME_LOAN": 6000, "CAR_LOAN": 1600,
                   "TD_RENEW": 0, "RD": 120, "MF_SIP": 350, "HEALTH_INS": 600, "WEALTH_UPGRADE": 3000}


@dataclass
class Action:
    code: str
    name: str
    description: str
    applicable: Callable[[Dict, Scenario], bool]
    levers: Callable[[Dict, Scenario], Levers]


def _rate_sensitive(r):
    return r["risk_profile"] == "conservative" or r["age"] >= 60


ACTIONS: List[Action] = [
    Action("RETENTION_CALL", "Priority retention call by RM",
           "Proactive RM call to address issues and reaffirm the relationship.",
           lambda r, s: r["attrition_prob"] >= 0.15 or s.competitor_gap_bps > 0 or s.salary_switch_prob > 0,
           lambda r, s: Levers(attr_mult=0.70, switch_mult=0.8, cost=500)),
    Action("RATE_MATCH_TD", "Preferential TD rate (+25 bps)",
           "Match competitor deposit pricing for 12 months on existing and migrating deposits.",
           lambda r, s: (r["casa_balance"] + r["td_total"]) >= 100000,
           lambda r, s: Levers(leak_mult=0.3, attr_mult=0.85 if _rate_sensitive(r) else 0.93, td_capture=0.6,
                               cost=(r["td_total"] + 0.3 * r["casa_balance"]) * 0.0025 / 4)),
    Action("LOYALTY_WAIVER", "Fee waiver + loyalty rewards",
           "Waive annual fees and add bonus reward points for 6 months.",
           lambda r, s: r["attrition_prob"] >= 0.1,
           lambda r, s: Levers(attr_mult=0.85, cost=1500)),
    Action("SALARY_PLUS", "Salary-account upgrade offer",
           "Premium salary account (free insurance, higher limits) to win back / keep payroll credits.",
           lambda r, s: r["employer_type"] == "salaried" and (r["salary_stopped_flag"] or s.salary_switch_prob > 0),
           lambda r, s: Levers(attr_mult=0.6, switch_mult=0.3, cost=2000)),
    Action("WEALTH_REVIEW", "Wealth advisory review & rebalance",
           "RM / advisor portfolio review; rebalance to the risk profile; reduce panic selling.",
           lambda r, s: r["aum_current"] >= 300000,
           lambda r, s: Levers(redeem_mult=0.4, attr_mult=0.85, aum_inflow_share=0.05, cost=2500)),
    Action("SIP_BUY_THE_DIP", "Staggered SIP / STP into equity",
           "Deploy idle cash gradually into diversified funds while markets are down.",
           lambda r, s: s.equity_shock_pct < 0 and r["risk_profile"] != "conservative" and r["idle_balance"] >= 100000,
           lambda r, s: Levers(aum_inflow_share=0.25, attr_mult=0.9, cost=300)),
    Action("FINANCIAL_WELLNESS", "EMI relief & financial wellness plan",
           "Restructure EMIs / payment holiday and budgeting support during income stress.",
           lambda r, s: s.income_shock_pct < 0 or r["credit_stress"] == 1,
           lambda r, s: Levers(attr_mult=0.8, cost=1000,
                               extra_revenue_3m=0.3 * r["loan_outstanding"] * 0.025 / 4)),
]


def _cross_sell_action(r: Dict, sc: Scenario, scorer: Scorer) -> Optional[Action]:
    stressed = r["credit_stress"] == 1 or (sc.income_shock_pct <= -10 and r["foir"] >= 0.45)
    for sp in scorer.shortlist(r, k=5):
        if sp.code in CREDIT and stressed:
            continue                                     # suitability: no credit under stress
        if sp.score < 60:
            return None
        conv = sp.score / 100 * 0.35                      # expected conversion in 3 months
        rev = PRODUCT_REVENUE.get(sp.code, 300) * 3 * conv
        if sp.code == "TD_RENEW":
            rev = r["td_maturing_amount"] * 0.015 / 4 * conv * 3
        return Action(f"CROSS_SELL_{sp.code}", f"Offer {sp.name}",
                      f"Highest-propensity eligible product (score {sp.score}); reasons: {'; '.join(sp.reasons[:2])}.",
                      lambda r, s: True,
                      lambda r, s, rev=rev: Levers(extra_revenue_3m=rev, attr_mult=0.93, cost=800))
    return None


def recommend(t_row: pd.DataFrame, sc: Scenario = PRESETS["Baseline"], scorer: Optional[Scorer] = None,
              top: int = 4) -> List[Dict]:
    """Rank actions for one customer (`t_row` = one-row slice of Agent 1's table)."""
    scorer = scorer or Scorer()
    r = t_row.iloc[0].to_dict()
    base = simulate(t_row, sc).iloc[0]
    candidates = [a for a in ACTIONS if a.applicable(r, sc)]
    xs = _cross_sell_action(r, sc, scorer)
    if xs:
        candidates.append(xs)
    out = []
    for a in candidates:
        lev = a.levers(r, sc)
        res = simulate(t_row, sc, lev).iloc[0]
        wealth = (res["aum"] - base["aum"]) * EXCESS_RETURN * 2 if lev.aum_inflow_share else 0.0
        bank = res["value"] - base["value"]
        net = bank + WEALTH_WEIGHT * max(wealth, 0)
        gain = net + lev.cost
        out.append({
            "code": a.code, "action": a.name, "why": a.description,
            "net_value": round(float(net)), "bank_value": round(float(bank)),
            "customer_wealth_gain": round(float(max(wealth, 0))), "gross_gain": round(float(gain)),
            "cost": round(float(lev.cost)),
            "attrition_before": round(float(base["attrition_prob"]), 3),
            "attrition_after": round(float(res["attrition_prob"]), 3),
            "deposits_delta": round(float(res["deposits"] - base["deposits"])),
            "aum_delta": round(float(res["aum"] - base["aum"])),
            "revenue_delta_3m": round(float(res["revenue_3m"] - base["revenue_3m"])),
            "roi_multiple": round(float(gain / lev.cost), 1) if lev.cost else None,   # gross gain per INR of cost
        })
    out.sort(key=lambda d: -d["net_value"])
    return [d for d in out if d["net_value"] > 0][:top] or [{
        "code": "NO_ACTION", "action": "Monitor - no action", "why": "No action adds value under this scenario.",
        "net_value": 0, "bank_value": 0, "customer_wealth_gain": 0, "gross_gain": 0, "cost": 0, "attrition_before": round(float(base["attrition_prob"]), 3),
        "attrition_after": round(float(base["attrition_prob"]), 3), "deposits_delta": 0, "aum_delta": 0,
        "revenue_delta_3m": 0, "roi_multiple": None}]
