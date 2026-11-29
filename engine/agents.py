"""JARVIS multi-agent layer.

Agent 1 - Customer Intelligence: profiles, predictive scores, 3-month forecasts, risk/opportunity radar.
Agent 2 - Digital Twin & Decision: scenario simulation, comparisons, risk/financial impact, Next Best Actions.
JARVIS - orchestrator: owns both agents' tools and decides which capability a question needs.

Each agent = a system prompt + a set of plain Python tools (type hints + docstrings become the tool
schemas) run by Gemini function calling (engine.agent.CopilotAgent). Every number the agents quote
comes from a tool result computed by the deterministic engines - the LLM reasons and explains.
"""
from typing import Callable, Dict, List, Optional

import pandas as pd

import config
from engine import nba
from engine.agent import CopilotAgent, CopilotTools, _clean
from engine.formatting import inr
from engine.intelligence import IntelligenceEngine
from engine.twin import PRESETS, Scenario, compare, monte_carlo, portfolio_impact, simulate

AGENT1, AGENT2, RM = "Agent 1 · Customer Intelligence", "Agent 2 · Digital Twin & Decision", "Product & leads"

PROMPTS = {
    "intelligence": """You are Agent 1 - Customer Intelligence - in JARVIS, the agentic banking digital twin of an Indian retail bank.
You build 360° customer understanding: profiles, predictive scores (attrition, cross-sell, engagement, health,
profitability), 3-month forecasts (balances, AUM, inflows/outflows, revenue), product needs and risk/opportunity flags.
Rules: use tools for every fact and number; never invent. Explain predictions with their drivers (attrition drivers,
forecast direction, matched signals). Customer IDs look like C000123 - use search_customers for names.
Answer in concise Markdown: one-line headline, then bullets or a small table. Indian notation (₹, L, Cr).""",
    "twin": """You are Agent 2 - Digital Twin & Decision Agent - in JARVIS, the agentic banking digital twin of an Indian retail bank.
You simulate customer and portfolio outcomes under market, economic, interest-rate, behavioural and business scenarios,
compare outcomes, quantify risk and financial impact, and recommend the optimal Next Best Actions (NBA).
Rules: use tools for every number; never invent. Preset scenarios: call list_scenarios; for custom what-ifs pass the
parameters (rate_change_bps, equity_shock_pct, inflation_change_pct, income_shock_pct, competitor_gap_bps,
spend_change_pct, salary_switch_prob). Always state baseline vs scenario, the key drivers, the risks and the best action
with its expected value and cost. Concise Markdown, Indian notation (₹, L, Cr).""",
    "jarvis": """You are JARVIS, the agentic decision-intelligence assistant of an Indian retail bank. You coordinate two agents' tools:
- Agent 1 Customer Intelligence: profiles, scores, attrition drivers, 3-month forecasts, at-risk lists, book KPIs, macro.
- Agent 2 Digital Twin & Decision: what-if scenarios for a customer or the whole book, comparisons, Monte Carlo ranges,
  Next Best Actions ranked by expected value.
- Product & leads: product shortlists, eligibility, lead lists, catalogue.
Plan the steps a question needs, call the right tools (chain them: e.g. find at-risk customers -> simulate -> recommend
NBA), then answer. Never invent numbers. Be proactive: flag risks and the action to take. Customer IDs look like C000123.
Answer in concise Markdown: a one-line headline, then bullets or a small table. Indian notation (₹, L, Cr).""",
}


def _scenario(name: str = "", rate_change_bps: float = 0, equity_shock_pct: float = 0, inflation_change_pct: float = 0,
              income_shock_pct: float = 0, competitor_gap_bps: float = 0, spend_change_pct: float = 0,
              salary_switch_prob: float = 0) -> Scenario:
    if name and name in PRESETS:
        return PRESETS[name]
    return Scenario(name or "Custom", rate_change_bps, equity_shock_pct, inflation_change_pct, income_shock_pct,
                    competitor_gap_bps, spend_change_pct, salary_switch_prob)


class JarvisTools:
    def __init__(self, engine: IntelligenceEngine, rm_tools: CopilotTools):
        self.e, self.rm = engine, rm_tools

    def groups(self) -> Dict[str, List[Callable]]:
        e, t = self.e, self.e.table

        # ---------------- Agent 1 ----------------
        def get_customer_intelligence(customer_id: str) -> dict:
            """Full intelligence report for one customer: scores (attrition probability, cross-sell, engagement, health,
            profitability), financials, 3-month forecasts with 80% bands, attrition drivers, risk and opportunity flags."""
            r = e.report(customer_id)
            return {"error": "customer not found"} if r is None else _clean(r)

        def find_at_risk_customers(risk_type: str = "attrition", segment: str = "", limit: int = 10) -> list:
            """Customers most at risk, highest first. risk_type: 'attrition' (ranked by value at risk), 'aum'
            (largest forecast AUM decline) or 'deposits' (largest forecast balance decline). Optional segment filter
            (Mass, Mass Affluent, Affluent, HNI)."""
            df = e.at_risk(risk_type, segment, min(limit, 25))
            cols = ["customer_id", "name", "segment", "attrition_prob", "value_at_risk", "aum_change_3m_fc_pct",
                    "balance_change_3m_fc_pct", "risk_flags"]
            return _clean(df[cols].assign(value_at_risk=df["value_at_risk"].map(inr)).to_dict("records"))

        def find_growth_opportunities(segment: str = "", limit: int = 10) -> list:
            """Customers with the strongest opportunities (cross-sell score, idle cash, rising wealth/income)."""
            df = t if not segment else t[t["segment"].str.lower() == segment.lower()]
            df = df[df["opportunity_flags"].map(len) > 0].sort_values(["cross_sell_score", "annual_profit"], ascending=False)
            cols = ["customer_id", "name", "segment", "cross_sell_score", "top_product", "opportunity_flags"]
            return _clean(df.head(min(limit, 25))[cols].to_dict("records"))

        def get_book_kpis() -> dict:
            """Bank-wide KPIs: deposits and AUM today vs 3-month forecast, profit, value at risk, risk/opportunity counts."""
            k = e.kpis()
            return _clean({**{x: inr(v) if isinstance(v, float) else v for x, v in k.items()},
                           "deposits_change_pct": round((k["deposits_f3"] / k["deposits"] - 1) * 100, 2),
                           "aum_change_pct": round((k["aum_f3"] / k["aum"] - 1) * 100, 2)})

        def get_attrition_model_card() -> dict:
            """How the attrition prediction model works: algorithm, target, holdout AUC, base rate, top drivers."""
            return _clean(e.model.card())

        def get_macro_snapshot() -> dict:
            """Latest external market / macro indicators and their 3-month change (repo rate, CPI, Nifty, G-sec,
            bank vs competitor FD rates, unemployment, GDP growth)."""
            m = e.macro
            last, prev = m.iloc[-1], m.iloc[-4]
            return _clean({c: {"latest": last[c], "3m_ago": prev[c]} for c in m.columns if c != "month"} |
                          {"as_of_month": last["month"]})

        # ---------------- Agent 2 ----------------
        def list_scenarios() -> list:
            """Preset what-if scenarios with their parameters and description."""
            return [s.as_dict() for s in PRESETS.values()]

        def simulate_customer_scenario(customer_id: str, scenario_name: str = "", rate_change_bps: float = 0,
                                       equity_shock_pct: float = 0, inflation_change_pct: float = 0,
                                       income_shock_pct: float = 0, competitor_gap_bps: float = 0,
                                       spend_change_pct: float = 0, salary_switch_prob: float = 0) -> dict:
            """Simulate one customer's 3-month outcome under a preset (scenario_name) or custom scenario vs baseline:
            CASA, TD, AUM, deposits, attrition probability, revenue, relationship value, plus a Monte Carlo P10-P90 range."""
            row = t[t["customer_id"] == customer_id]
            if row.empty:
                return {"error": "customer not found"}
            sc = _scenario(scenario_name, rate_change_bps, equity_shock_pct, inflation_change_pct, income_shock_pct,
                           competitor_gap_bps, spend_change_pct, salary_switch_prob)
            c = compare(row, sc).iloc[0]
            mc = monte_carlo(row, sc, n=300)
            keys = ["casa", "td", "aum", "deposits", "attrition_prob", "revenue_3m", "value"]
            return _clean({"scenario": sc.as_dict(),
                           "baseline": {k: c[f"{k}_base"] for k in keys}, "scenario_outcome": {k: c[f"{k}_scn"] for k in keys},
                           "monte_carlo": {k: v for k, v in mc.items() if k != "samples"}})

        def compare_scenarios_for_customer(customer_id: str, scenario_names: List[str]) -> list:
            """Compare several preset scenarios for one customer side by side (deposits, AUM, attrition, revenue, value)."""
            row = t[t["customer_id"] == customer_id]
            if row.empty:
                return [{"error": "customer not found"}]
            out = []
            for n in scenario_names:
                if n not in PRESETS:
                    out.append({"scenario": n, "error": f"unknown; choose from {list(PRESETS)}"})
                    continue
                s = simulate(row, PRESETS[n]).iloc[0]
                out.append({"scenario": n, **{k: s[k] for k in ["deposits", "aum", "attrition_prob", "revenue_3m", "value"]}})
            return _clean(out)

        def recommend_next_best_actions(customer_id: str, scenario_name: str = "Baseline", rate_change_bps: float = 0,
                                        equity_shock_pct: float = 0, income_shock_pct: float = 0,
                                        competitor_gap_bps: float = 0, salary_switch_prob: float = 0) -> list:
            """Rank Next Best Actions for a customer under a scenario by expected net value (bank value + customer wealth
            gain - cost), with attrition before/after, deposit/AUM/revenue deltas and ROI. Suitability rules applied."""
            row = t[t["customer_id"] == customer_id]
            if row.empty:
                return [{"error": "customer not found"}]
            sc = _scenario(scenario_name if scenario_name != "Custom" else "", rate_change_bps, equity_shock_pct, 0,
                           income_shock_pct, competitor_gap_bps, 0, salary_switch_prob)
            return _clean(nba.recommend(row, sc, e.scorer))

        def simulate_portfolio_scenario(scenario_name: str = "", rate_change_bps: float = 0, equity_shock_pct: float = 0,
                                        inflation_change_pct: float = 0, income_shock_pct: float = 0,
                                        competitor_gap_bps: float = 0, spend_change_pct: float = 0,
                                        salary_switch_prob: float = 0) -> dict:
            """Stress-test the whole book: change in deposits, AUM, 3-month revenue, value, high-attrition customers,
            leakage and redemptions vs baseline, by segment, plus the 5 most impacted customers."""
            sc = _scenario(scenario_name, rate_change_bps, equity_shock_pct, inflation_change_pct, income_shock_pct,
                           competitor_gap_bps, spend_change_pct, salary_switch_prob)
            r = portfolio_impact(t, sc)
            worst = r["detail"].head(5)[["customer_id", "name", "segment", "value_change"]]
            return _clean({"scenario": sc.as_dict(),
                           "deposits_change": inr(r["deposits_scn"] - r["deposits_base"]),
                           "aum_change": inr(r["aum_scn"] - r["aum_base"]),
                           "revenue_3m_change": inr(r["revenue_scn"] - r["revenue_base"]),
                           "relationship_value_change": inr(r["value_scn"] - r["value_base"]),
                           "high_attrition_customers": {"baseline": r["high_risk_base"], "scenario": r["high_risk_scn"]},
                           "deposit_leakage": inr(r["leakage"]), "aum_redemptions": inr(r["redemptions"]),
                           "by_segment": r["by_segment"].round(0).to_dict("records"),
                           "most_impacted": worst.to_dict("records")})

        rm = {f.__name__: f for f in self.rm.functions()}
        return {
            AGENT1: [get_customer_intelligence, find_at_risk_customers, find_growth_opportunities, get_book_kpis,
                     get_attrition_model_card, get_macro_snapshot, rm["search_customers"]],
            AGENT2: [list_scenarios, simulate_customer_scenario, compare_scenarios_for_customer,
                     recommend_next_best_actions, simulate_portfolio_scenario],
            RM: [rm["get_product_recommendations"], rm["check_product_eligibility"], rm["find_leads"],
                 rm["get_product_catalog"]],
        }

    def for_agent(self, agent: str) -> List[Callable]:
        g = self.groups()
        if agent == "intelligence":
            return g[AGENT1] + g[RM]
        if agent == "twin":
            return g[AGENT2] + [g[AGENT1][0], g[AGENT1][1], g[AGENT1][6]]   # + intelligence, at-risk, search
        return g[AGENT1] + g[AGENT2] + g[RM]

    def owner(self) -> Dict[str, str]:
        """tool name -> owning agent label (for UI chips)."""
        return {f.__name__: label for label, fns in self.groups().items() for f in fns}


AGENT_LABELS = {"jarvis": "JARVIS · Orchestrator", "intelligence": AGENT1, "twin": AGENT2}


def build_agent(agent: str, api_key: Optional[str], tools: JarvisTools) -> CopilotAgent:
    from engine.llm import get_provider
    models = config.GEMINI_AGENT_MODELS
    provider = get_provider("gemini", api_key, model=models[0], fallback_models=models[1:])
    return CopilotAgent(provider, tools.for_agent(agent), prompt=PROMPTS[agent])
