"""RM Copilot: an agent that answers free-form questions by calling the engine's tools.

Runs on Gemini function calling (google-genai automatic function calling): the model decides which
tools to call, the SDK executes them and loops until the model writes a final answer.
Every number in an answer comes from a tool result, i.e. from the knowledge base.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from google.genai import types

import config
from engine.llm import LLMError
from engine.portfolio import find_leads as _find_leads
from engine.portfolio import summary as _summary
from engine.retriever import Retriever
from engine.scorer import Scorer

AGENT_PROMPT = """You are RM Copilot, an assistant for relationship managers and sales executives at an Indian retail bank.
You have tools over the bank's customer knowledge base (synthetic data) and product rules.

How to work:
- Use tools for every fact. Never invent customers, numbers or products. If a tool returns nothing, say so.
- Customer IDs look like C000123. If the user gives a name, call search_customers first.
- For "what should I sell to X" use get_product_recommendations; for "why not product P" use check_product_eligibility; for "who should I call for product P" use find_leads; for portfolio questions use get_portfolio_summary.
- Product codes: PREMIUM_CC, STD_CC, PERSONAL_LOAN, HOME_LOAN, CAR_LOAN, TD_RENEW, RD, MF_SIP, HEALTH_INS, WEALTH_UPGRADE.
- Never recommend credit (cards, loans) to customers who fail eligibility.
- Answer concisely in Markdown: short lead sentence, then bullets or a small table. Use Indian money notation (₹, L, Cr)."""


def _clean(obj):
    """Make tool results JSON-safe (numpy/pandas scalars -> Python)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), 2)
    return obj


class CopilotTools:
    """Plain Python functions exposed to the model. Type hints + docstrings become the tool schemas."""

    def __init__(self, retriever: Retriever, scorer: Scorer, portfolio: pd.DataFrame, n_customers: int):
        self.r, self.s, self.pf, self.n = retriever, scorer, portfolio, n_customers

    def functions(self):
        r, s, pf, n = self.r, self.s, self.pf, self.n

        def search_customers(query: str) -> list:
            """Find customers by customer ID or (part of) name. Returns up to 10 matches."""
            return _clean(r.search(query, limit=10).to_dict("records"))

        def get_customer_profile(customer_id: str) -> dict:
            """Full fact sheet for one customer: profile, income, balances, deposits, spending, products held, bureau data."""
            ctx = r.get_context(customer_id)
            return {"error": "customer not found"} if ctx is None else {"fact_sheet": ctx.fact_sheet}

        def get_product_recommendations(customer_id: str) -> dict:
            """Rule-based next-best-product shortlist for a customer: score 0-100 and the matched reasons per product."""
            ctx = r.get_context(customer_id)
            if ctx is None:
                return {"error": "customer not found"}
            short = s.shortlist(ctx.features)
            return _clean({"customer": ctx.profile["name"], "shortlist": [
                {"product_code": p.code, "product": p.name, "score": p.score, "reasons": p.reasons} for p in short]})

        def check_product_eligibility(customer_id: str, product_code: str) -> dict:
            """Explain whether a customer is eligible for a product, listing failed rules or matched signals."""
            ctx = r.get_context(customer_id)
            if ctx is None:
                return {"error": "customer not found"}
            if product_code not in s.by_code:
                return {"error": f"unknown product code, use one of {list(s.by_code)}"}
            sp = s.score_product(s.by_code[product_code], ctx.features)
            return _clean({"product": sp.name, "eligible": sp.eligible, "score": sp.score,
                           "failed_rules": sp.failed_rules, "matched_signals": sp.reasons})

        def find_leads(product_code: str, city: str = "", segment: str = "", min_score: int = 60,
                       limit: int = 10) -> list:
            """Best customers to approach for a product, highest score first. Optional filters: city (e.g. Mumbai),
            segment (Mass, Mass Affluent, Affluent, HNI), minimum score."""
            df = _find_leads(pf, product_code, city, segment, min_score, limit=min(limit, 25))
            return _clean(df[["customer_id", "name", "age", "city", "segment", "score", "top_reason"]].to_dict("records"))

        def get_product_catalog() -> list:
            """All products the bank can recommend, with description and fees."""
            return [{"product_code": p["code"], "name": p["name"], "category": p["category"],
                     "description": p["description"], "fees": p["fees"]} for p in s.catalogue]

        def get_portfolio_summary() -> dict:
            """Portfolio-wide opportunity counts: how many customers are good prospects (score >= 60) for each product."""
            sm = _summary(pf, n)
            by = sm.pop("by_product").reset_index().to_dict("records")
            return _clean({**sm, "by_product": by})

        return [search_customers, get_customer_profile, get_product_recommendations, check_product_eligibility,
                find_leads, get_product_catalog, get_portfolio_summary]


class CopilotAgent:
    """Stateful chat agent. Needs a GeminiProvider (uses its client and model fallback chain)."""

    def __init__(self, provider, tools, prompt: str = AGENT_PROMPT):
        """`tools`: a CopilotTools instance or a plain list of Python functions."""
        if getattr(provider, "name", "") != "gemini":
            raise LLMError("The agents run on Gemini function calling - select the Gemini provider.")
        self.provider, self.prompt = provider, prompt
        self.tools = tools.functions() if hasattr(tools, "functions") else list(tools)
        self.history: List[types.Content] = []

    def reset(self):
        self.history = []

    def send(self, message: str) -> Tuple[str, List[Dict]]:
        """Returns (answer_markdown, tool_calls[{name, args}])."""
        contents = self.history + [types.Content(role="user", parts=[types.Part(text=message)])]
        cfg = types.GenerateContentConfig(
            system_instruction=self.prompt, tools=self.tools, temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=8),
            thinking_config=self.provider.thinking())
        response, used, _ = self.provider._generate(contents, cfg)
        afc: Optional[list] = response.automatic_function_calling_history or []
        new_turns = afc[len(contents):] if len(afc) >= len(contents) else afc
        calls = [{"name": p.function_call.name, "args": dict(p.function_call.args or {})}
                 for c in new_turns for p in (c.parts or []) if getattr(p, "function_call", None)]
        final = response.candidates[0].content if response.candidates else None
        # AFC history already contains the input contents plus every call/response turn.
        self.history = (list(afc) if afc else contents) + ([final] if final else [])
        return (response.text or "").strip() or "(no answer returned)", calls


def build_copilot(api_key: Optional[str], tools: CopilotTools) -> CopilotAgent:
    from engine.llm import get_provider
    models = config.GEMINI_AGENT_MODELS
    return CopilotAgent(get_provider("gemini", api_key, model=models[0], fallback_models=models[1:]), tools)
