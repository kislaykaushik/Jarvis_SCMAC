"""Tests for the product features: portfolio scoring / leads, outreach drafts, copilot tools."""
import sys
from functools import lru_cache
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import outreach  # noqa: E402
from engine.agent import CopilotAgent, CopilotTools  # noqa: E402
from engine.llm import LLMError  # noqa: E402
from engine.portfolio import find_leads, load_features, score_portfolio, summary  # noqa: E402
from engine.retriever import Retriever  # noqa: E402
from engine.scorer import Scorer  # noqa: E402


@lru_cache(maxsize=1)
def portfolio():
    feats = load_features()
    return score_portfolio(feats, Scorer()), feats


def test_portfolio_and_leads():
    pf, feats = portfolio()
    assert pf["customer_id"].nunique() > 0.8 * len(feats)
    assert pf.groupby("customer_id")["rank"].min().eq(1).all()
    leads = find_leads(pf, "PREMIUM_CC", min_score=80, limit=20)
    assert len(leads) > 0 and leads["score"].is_monotonic_decreasing and (leads["score"] >= 80).all()
    sm = summary(pf, len(feats))
    assert sm["opportunities"] == int((pf["score"] >= 60).sum())


def test_outreach_templates_are_compliant():
    ctx = Retriever().get_context("C000024")   # credit-stressed persona in the default dataset
    sp = Scorer().shortlist(ctx.features)[0]
    for ch in outreach.CHANNELS:
        text, mode = outreach.draft(None, ctx, sp, ch, rm_name="Priya")
        assert mode == "offline" and text and "Priya" in text
        assert "CIBIL" not in text and "FOIR" not in text and str(int(ctx.features["cibil_score"])) not in text
    assert "STOP" in outreach.draft(None, ctx, sp, "WhatsApp")[0]


def test_copilot_tools():
    pf, feats = portfolio()
    fns = {f.__name__: f for f in CopilotTools(Retriever(), Scorer(), pf, len(feats)).functions()}
    assert fns["search_customers"]("C000017")[0]["customer_id"] == "C000017"
    assert "fact_sheet" in fns["get_customer_profile"]("C000017")
    rec = fns["get_product_recommendations"]("C000017")
    assert rec["shortlist"] and isinstance(rec["shortlist"][0]["score"], int)
    el = fns["check_product_eligibility"]("C000024", "PERSONAL_LOAN")
    assert el["eligible"] is False and el["failed_rules"]
    assert "error" in fns["check_product_eligibility"]("C000017", "NOPE")
    leads = fns["find_leads"]("CAR_LOAN", limit=5)
    assert 0 < len(leads) <= 5 and isinstance(leads[0]["score"], int)
    assert len(fns["get_product_catalog"]()) == 10
    assert fns["get_portfolio_summary"]()["by_product"]


def test_copilot_requires_gemini():
    with pytest.raises(LLMError):
        CopilotAgent(type("P", (), {"name": "claude"})(), CopilotTools(Retriever(), Scorer(), *portfolio()[:1], 1))
