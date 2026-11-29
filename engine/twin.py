"""Agent 2 - Digital Twin scenario engine.

Simulates how each customer's 3-month outcome (CASA, term deposits, AUM, attrition, revenue, value)
changes under hypothetical market, economic, interest-rate, behavioural and business scenarios.

Starting point = Agent 1's baseline: the 3-month forecasts and the ML attrition probability.
Scenario shocks are applied through behavioural elasticities that depend on the customer's own
profile (risk appetite, age, balances, equity share, current attrition risk). The same vectorised
function serves one customer, a segment or the whole book, and a Monte Carlo mode samples
uncertainty in markets and behaviour to give P10/P50/P90 ranges.

Elasticities are transparent, documented assumptions (see ELASTICITY) - in production they would be
calibrated on historical responses to past rate cycles, market drawdowns and campaigns.
"""
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---- documented assumptions -------------------------------------------------------------------
ELASTICITY = {
    "casa_to_td_per_25bps": 0.035,     # share of CASA moving into TDs per +25 bps rate hike (rate-sensitive customer)
    "leak_per_25bps_gap": 0.012,       # share of deposits leaking to competitors per +25 bps competitor premium
    "debt_duration_years": 3.0,        # rate sensitivity of debt funds
    "panic_redeem": {"conservative": 0.50, "moderate": 0.25, "aggressive": 0.05},  # x |equity shock|
    "bull_inflow": {"conservative": 0.05, "moderate": 0.15, "aggressive": 0.30},  # x equity gain, from idle cash
    "income_pass_through": 0.6,        # share of an income shock that hits balances (rest absorbed by spend cuts)
    "inflation_to_spend": 0.8,         # spend rises 0.8% per +1% inflation
    "casa_spread_per_100bps": 0.5,     # CASA margin widens by 0.5pp per +100 bps policy rate
}
MARGIN = {"casa": 0.030, "td": 0.015, "aum": 0.0075}       # annual net margin on each balance
RETENTION_YEARS = 2                                         # value horizon for a retained relationship


@dataclass
class Scenario:
    name: str = "Baseline"
    rate_change_bps: float = 0.0          # policy (repo) rate change
    equity_shock_pct: float = 0.0         # equity market move over the horizon
    inflation_change_pct: float = 0.0     # change in CPI inflation (pp)
    income_shock_pct: float = 0.0         # salary / business income change
    competitor_gap_bps: float = 0.0       # extra premium competitors pay on deposits vs today
    spend_change_pct: float = 0.0         # discretionary spend change
    salary_switch_prob: float = 0.0       # behavioural: probability the salary account moves away
    description: str = ""

    def as_dict(self) -> Dict:
        return asdict(self)


PRESETS: Dict[str, Scenario] = {s.name: s for s in [
    Scenario("Baseline", description="No shock: Agent 1's 3-month forecast."),
    Scenario("RBI hikes 50 bps", rate_change_bps=50, inflation_change_pct=0.5,
             description="Policy tightening: deposit rates rise, CASA migrates to TDs, debt funds mark down."),
    Scenario("RBI cuts 50 bps", rate_change_bps=-50, equity_shock_pct=4,
             description="Easing: deposit yields fall, equities rally, TD renewals at risk."),
    Scenario("Equity crash -20%", equity_shock_pct=-20, competitor_gap_bps=10,
             description="Sharp market drawdown: AUM marks down, panic redemptions from cautious investors."),
    Scenario("Recession", income_shock_pct=-12, equity_shock_pct=-12, spend_change_pct=-8, rate_change_bps=-25,
             salary_switch_prob=0.03, description="Job losses and income cuts, weaker markets, defensive spending."),
    Scenario("Competitor rate war", competitor_gap_bps=75,
             description="Competitors pay +75 bps more on FDs and savings: deposit leakage and attrition."),
    Scenario("Inflation spike", inflation_change_pct=2.0, rate_change_bps=25, spend_change_pct=4,
             description="Prices jump 2pp: spending rises, savings fall, mild tightening."),
    Scenario("Bull market +15%", equity_shock_pct=15,
             description="Strong rally: AUM grows, investors move idle cash into funds."),
    Scenario("Salary-account migration", salary_switch_prob=0.25, competitor_gap_bps=25,
             description="Employer payroll tie-up with a rival bank: salary credits move away."),
]}


@dataclass
class Levers:
    """Effects of a Next Best Action on the twin (multipliers on behaviour, plus direct value)."""
    attr_mult: float = 1.0          # x attrition probability
    leak_mult: float = 1.0          # x competitor leakage
    redeem_mult: float = 1.0        # x panic redemptions
    switch_mult: float = 1.0        # x salary-switch probability
    td_capture: float = 0.0         # share of leaked / migrating money recaptured into our TDs
    aum_inflow_share: float = 0.0   # share of idle cash moved into AUM
    extra_revenue_3m: float = 0.0   # direct revenue from the action (e.g. a cross-sold product)
    cost: float = 0.0


def _rate_sensitivity(t: pd.DataFrame) -> np.ndarray:
    s = 0.6 + 0.4 * (t["risk_profile"] == "conservative") + 0.3 * (t["age"] >= 60) - 0.2 * (t["risk_profile"] == "aggressive")
    return s.clip(0.2, 1.3).to_numpy()


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def simulate(t: pd.DataFrame, sc: Scenario, lev: Optional[Levers] = None,
             noise: Optional[Dict[str, np.ndarray]] = None) -> pd.DataFrame:
    """Vectorised 3-month outcome for every row of Agent 1's table `t` under scenario `sc`.
    `noise` (Monte Carlo) holds per-row multipliers: 'elastic', 'equity' (additive pp), 'behaviour'."""
    lev = lev or Levers()
    n = len(t)
    e_mult = noise["elastic"] if noise else np.ones(n)
    eq_shock = sc.equity_shock_pct / 100 + (noise["equity"] if noise else 0.0)
    b_mult = noise["behaviour"] if noise else np.ones(n)
    rs = _rate_sensitivity(t) * e_mult

    casa0 = t["balance_f3"].to_numpy(float)                    # baseline (Agent 1 forecast)
    td0 = t["td_total"].to_numpy(float)
    aum0 = t["aum_f3"].to_numpy(float)
    eq_share = t["aum_equity_share"].to_numpy(float)
    inflow = t["avg_inflow_3m"].to_numpy(float)
    spend = t["total_monthly_debit"].to_numpy(float)
    idle = t["idle_balance"].to_numpy(float)
    risk = t["risk_profile"].to_numpy()
    p0 = t["attrition_prob"].to_numpy(float)

    # 1) rates: CASA <-> TD migration (cuts nudge money out of TDs into CASA / funds)
    mig = np.clip(ELASTICITY["casa_to_td_per_25bps"] * sc.rate_change_bps / 25 * rs, -0.15, 0.40)
    move = np.where(mig >= 0, casa0 * mig, td0 * mig * 0.5)
    casa, td = casa0 - move, td0 + move

    # 2) income, spend & inflation shocks hit CASA over 3 months
    income_hit = inflow * sc.income_shock_pct / 100 * ELASTICITY["income_pass_through"] * 3
    spend_hit = spend * (sc.spend_change_pct + ELASTICITY["inflation_to_spend"] * sc.inflation_change_pct) / 100 * 3
    casa = casa + income_hit * e_mult - spend_hit * e_mult

    # 3) behavioural: salary switching
    switch = np.clip(sc.salary_switch_prob * b_mult * lev.switch_mult * (1 + p0), 0, 1)
    casa = casa - switch * inflow * 2               # ~2 months of salary credits lost in the window

    # 4) competitor premium: leakage of deposits
    leak_rate = np.clip(ELASTICITY["leak_per_25bps_gap"] * max(sc.competitor_gap_bps, 0) / 25 * rs * (1 + 2 * p0)
                        * lev.leak_mult, 0, 0.5)
    leak = leak_rate * (casa.clip(0) + td)
    recaptured = leak * lev.td_capture
    casa, td = casa - leak_rate * casa.clip(0), td - leak_rate * td + recaptured

    # 5) wealth: market move on equity, duration on debt, panic redemptions / bull inflows
    debt_move = -ELASTICITY["debt_duration_years"] * sc.rate_change_bps / 10000
    aum = aum0 * (eq_share * (1 + eq_shock) + (1 - eq_share) * (1 + debt_move))
    panic = np.array([ELASTICITY["panic_redeem"][r] for r in risk]) * np.abs(np.minimum(eq_shock, 0)) * b_mult
    bull = np.array([ELASTICITY["bull_inflow"][r] for r in risk]) * np.maximum(eq_shock, 0) * b_mult
    redeemed = aum * panic * lev.redeem_mult
    aum = aum - redeemed + idle * bull
    casa = casa + redeemed * 0.5 - idle * bull                  # half of redemptions park in CASA, half leave
    invest = idle * lev.aum_inflow_share
    aum, casa = aum + invest, casa - invest

    # 6) attrition under the scenario (log-odds shifts), then the action's effect
    shift = (0.9 * max(sc.competitor_gap_bps, 0) / 50 * rs + 2.5 * switch
             + 0.025 * max(0, -sc.income_shock_pct) + 0.015 * max(0, -sc.equity_shock_pct) * (aum0 > 0)
             + 0.12 * max(0, sc.inflation_change_pct))
    p = 1 / (1 + np.exp(-(_logit(p0) + shift)))
    p = np.clip(p * lev.attr_mult, 0, 1)

    # 7) money: 3-month revenue and relationship value
    casa = casa.clip(0)
    casa_margin = MARGIN["casa"] + ELASTICITY["casa_spread_per_100bps"] / 100 * sc.rate_change_bps / 100
    bal_rev = casa * casa_margin / 4 + td * MARGIN["td"] / 4 + aum * MARGIN["aum"] / 4
    other = (t["monthly_revenue"] - t["casa_balance"] * MARGIN["casa"] / 12 - t["aum_current"] * MARGIN["aum"] / 12
             - t["td_total"] * MARGIN["td"] / 12).clip(lower=0).to_numpy() * 3
    revenue = (bal_rev + other) * (1 - 0.5 * p) + lev.extra_revenue_3m
    annual_profit = np.maximum(t["annual_profit"].to_numpy(float), 0)
    retained_value = (1 - p) * annual_profit * RETENTION_YEARS
    value = revenue + retained_value - lev.cost

    out = pd.DataFrame({
        "customer_id": t["customer_id"].to_numpy(), "casa": casa.round(0), "td": td.round(0), "aum": aum.round(0),
        "deposits": (casa + td).round(0), "attrition_prob": p.round(3), "revenue_3m": revenue.round(0),
        "value": value.round(0), "leakage": leak.round(0), "redemptions": redeemed.round(0),
        "deposits_at_risk": (p * (casa + td)).round(0)})
    return out


def compare(t: pd.DataFrame, sc: Scenario, lev: Optional[Levers] = None) -> pd.DataFrame:
    """Baseline vs scenario (vs scenario + action) side by side, per customer."""
    base = simulate(t, PRESETS["Baseline"])
    shock = simulate(t, sc)
    out = base.add_suffix("_base").rename(columns={"customer_id_base": "customer_id"})
    out = out.merge(shock.add_suffix("_scn").rename(columns={"customer_id_scn": "customer_id"}), on="customer_id")
    if lev is not None:
        act = simulate(t, sc, lev)
        out = out.merge(act.add_suffix("_nba").rename(columns={"customer_id_nba": "customer_id"}), on="customer_id")
    return out


def monte_carlo(row: pd.DataFrame, sc: Scenario, lev: Optional[Levers] = None, n: int = 500,
                seed: int = 7) -> Dict:
    """Uncertainty for one customer: sample elasticities, market path and behaviour; also simulate churn."""
    rng = np.random.default_rng(seed)
    t = pd.concat([row] * n, ignore_index=True)
    noise = {"elastic": rng.lognormal(0, 0.3, n), "behaviour": rng.lognormal(0, 0.4, n),
             "equity": rng.normal(0, 0.042 * np.sqrt(3), n)}
    sim = simulate(t, sc, lev, noise)
    churned = rng.random(n) < sim["attrition_prob"].to_numpy()
    deposits = np.where(churned, sim["deposits"] * 0.2, sim["deposits"])       # churners withdraw ~80%
    aum = np.where(churned, sim["aum"] * 0.3, sim["aum"])
    q = lambda x: {"p10": float(np.percentile(x, 10)), "p50": float(np.percentile(x, 50)),  # noqa: E731
                   "p90": float(np.percentile(x, 90))}
    return {"n_paths": n, "churn_probability": float(churned.mean()), "deposits": q(deposits), "aum": q(aum),
            "revenue_3m": q(sim["revenue_3m"]), "value": q(sim["value"]),
            "samples": pd.DataFrame({"deposits": deposits, "aum": aum, "value": sim["value"]})}


def portfolio_impact(t: pd.DataFrame, sc: Scenario) -> Dict:
    """Book-level impact of a scenario vs baseline, with a segment breakdown."""
    c = compare(t, sc)
    c = c.merge(t[["customer_id", "segment", "name", "annual_profit"]], on="customer_id")
    agg = lambda col: float(c[col].sum())  # noqa: E731
    seg = c.groupby("segment").apply(lambda g: pd.Series({
        "customers": len(g),
        "deposits_change": g["deposits_scn"].sum() - g["deposits_base"].sum(),
        "aum_change": g["aum_scn"].sum() - g["aum_base"].sum(),
        "revenue_change": g["revenue_3m_scn"].sum() - g["revenue_3m_base"].sum(),
        "high_risk_after": int((g["attrition_prob_scn"] >= 0.5).sum())})).reset_index()
    c["value_change"] = c["value_scn"] - c["value_base"]
    return {
        "scenario": sc.as_dict(),
        "deposits_base": agg("deposits_base"), "deposits_scn": agg("deposits_scn"),
        "aum_base": agg("aum_base"), "aum_scn": agg("aum_scn"),
        "revenue_base": agg("revenue_3m_base"), "revenue_scn": agg("revenue_3m_scn"),
        "value_base": agg("value_base"), "value_scn": agg("value_scn"),
        "high_risk_base": int((c["attrition_prob_base"] >= 0.5).sum()),
        "high_risk_scn": int((c["attrition_prob_scn"] >= 0.5).sum()),
        "leakage": agg("leakage_scn"), "redemptions": agg("redemptions_scn"),
        "by_segment": seg, "detail": c.sort_values("value_change"),
    }
