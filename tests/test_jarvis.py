"""JARVIS tests: Agent 1 (intelligence, forecasts, attrition model), Agent 2 (scenario engine, Monte Carlo, NBA)
and the agents' tools. Deterministic - no LLM calls."""
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from engine import nba  # noqa: E402
from engine.agent import CopilotTools  # noqa: E402
from engine.agents import AGENT1, AGENT2, JarvisTools  # noqa: E402
from engine.forecast import damped_trend  # noqa: E402
from engine.intelligence import IntelligenceEngine  # noqa: E402
from engine.portfolio import load_features, score_portfolio  # noqa: E402
from engine.retriever import Retriever  # noqa: E402
from engine.twin import PRESETS, Levers, Scenario, monte_carlo, portfolio_impact, simulate  # noqa: E402


@lru_cache(maxsize=1)
def engine():
    return IntelligenceEngine()


@lru_cache(maxsize=1)
def personas():
    with sqlite3.connect(config.DB_PATH) as con:
        return pd.read_sql_query("SELECT customer_id, persona FROM customers", con).set_index("customer_id")["persona"]


def first(persona, cond=None):
    t = engine().table.join(personas(), on="customer_id")
    t = t[t["persona"] == persona]
    if cond is not None:
        t = t[cond(t)]
    return t["customer_id"].iloc[0]


# ---------------- forecasting ----------------
def test_damped_trend_direction_and_band():
    up = np.array([[100, 110, 120, 130, 140, 150]])
    fc = damped_trend(up, horizon=3)
    assert (np.diff(fc.mean[0]) > 0).all() and fc.mean[0, -1] < 150 + 3 * 10    # rising but damped
    assert (fc.lo <= fc.mean).all() and (fc.hi >= fc.mean).all()
    assert (damped_trend(np.array([[5, 3, 1, 0, 0, 0]])).mean >= 0).all()          # non-negative


# ---------------- Agent 1 ----------------
def test_attrition_model_quality_and_personas():
    e = engine()
    assert e.model.auc >= 0.75
    t = e.table.join(personas(), on="customer_id")
    by = t.groupby("persona")["attrition_prob"].mean()
    assert by["churn_risk"] > 0.6 > by["general"]
    assert by["wealth_drain"] > by["general"]


def test_forecasts_flag_aum_erosion_for_wealth_drain():
    t = engine().table.join(personas(), on="customer_id")
    wd = t[t["persona"] == "wealth_drain"]
    assert (wd["risk_flags"].map(lambda x: "AUM erosion" in x)).mean() > 0.8
    assert wd["aum_change_3m_fc_pct"].median() < 0


def test_report_and_drivers_are_explainable():
    e = engine()
    cid = first("churn_risk")
    rep = e.report(cid)
    assert rep["scores"]["attrition_band"] == "High"
    assert len(rep["forecast_3m"]["series"]["balance"]["forecast_3m"]) == 3
    top = e.drivers(cid, 3)
    assert any(d["factor"] == "Salary credits stopped" and d["impact"] > 0 for d in top)
    fr = e.forecast_frame(cid, "balance")
    assert {"actual", "forecast", "lo", "hi"} <= set(fr.columns) and len(fr) == len(e.months) + 3


# ---------------- Agent 2 ----------------
def test_baseline_matches_forecast():
    t = engine().table
    out = simulate(t, PRESETS["Baseline"])
    assert np.allclose(out["deposits"], (t["balance_f3"].clip(lower=0) + t["td_total"]).round(0), atol=1)


def test_scenarios_move_in_the_right_direction():
    t = engine().table
    base = simulate(t, PRESETS["Baseline"])
    hike = simulate(t, Scenario(rate_change_bps=100))
    crash = simulate(t, PRESETS["Equity crash -20%"])
    war = simulate(t, PRESETS["Competitor rate war"])
    assert hike["td"].sum() > base["td"].sum() and hike["casa"].sum() < base["casa"].sum()
    assert crash["aum"].sum() < base["aum"].sum()
    assert war["deposits"].sum() < base["deposits"].sum()
    assert (war["attrition_prob"] >= base["attrition_prob"] - 1e-9).all()


def test_levers_reduce_risk():
    t = engine().table
    sc = PRESETS["Competitor rate war"]
    plain, helped = simulate(t, sc), simulate(t, sc, Levers(attr_mult=0.7, leak_mult=0.3))
    assert helped["attrition_prob"].sum() < plain["attrition_prob"].sum()
    assert helped["leakage"].sum() < plain["leakage"].sum()


def test_portfolio_impact_and_monte_carlo():
    t = engine().table
    r = portfolio_impact(t, PRESETS["Recession"])
    assert r["value_scn"] < r["value_base"] and r["high_risk_scn"] >= r["high_risk_base"]
    assert set(r["by_segment"]["segment"]) == {"Mass", "Mass Affluent", "Affluent", "HNI"}
    cid = first("wealth_drain")
    mc = monte_carlo(t[t["customer_id"] == cid], PRESETS["Equity crash -20%"], n=200)
    assert mc["aum"]["p10"] <= mc["aum"]["p50"] <= mc["aum"]["p90"] and 0 <= mc["churn_probability"] <= 1


def test_nba_prioritises_retention_and_respects_suitability():
    e, t = engine(), engine().table
    cid = first("churn_risk")
    recs = nba.recommend(t[t["customer_id"] == cid], PRESETS["Competitor rate war"], e.scorer)
    assert recs[0]["net_value"] > 0 and recs[0]["attrition_after"] < recs[0]["attrition_before"]
    assert recs == sorted(recs, key=lambda d: -d["net_value"])
    stressed = t.join(personas(), on="customer_id")
    stressed = stressed[(stressed["persona"] == "credit_stressed")].head(40)
    for cid in stressed["customer_id"]:
        for d in nba.recommend(t[t["customer_id"] == cid], PRESETS["Recession"], e.scorer):
            assert not any(code in d["code"] for code in nba.CREDIT), (cid, d["code"])


# ---------------- agent tools ----------------
def test_jarvis_tools():
    e = engine()
    feats = load_features()
    jt = JarvisTools(e, CopilotTools(Retriever(), e.scorer, score_portfolio(feats, e.scorer), len(feats)))
    groups = jt.groups()
    assert len(groups[AGENT1]) >= 6 and len(groups[AGENT2]) == 5
    fns = {f.__name__: f for f in jt.for_agent("jarvis")}
    cid = first("churn_risk")
    assert fns["get_customer_intelligence"](cid)["scores"]["attrition_band"] == "High"
    assert len(fns["find_at_risk_customers"]("aum", "", 5)) == 5
    sim = fns["simulate_customer_scenario"](cid, "Competitor rate war")
    assert sim["scenario_outcome"]["attrition_prob"] >= sim["baseline"]["attrition_prob"]
    custom = fns["simulate_customer_scenario"](cid, "", rate_change_bps=100)
    assert custom["scenario"]["name"] == "Custom"
    assert fns["recommend_next_best_actions"](cid, "Competitor rate war")[0]["net_value"] > 0
    port = fns["simulate_portfolio_scenario"]("Equity crash -20%")
    assert port["aum_change"].startswith("-")
    assert jt.owner()["simulate_portfolio_scenario"] == AGENT2
    assert "error" in fns["get_customer_intelligence"]("C999999")
