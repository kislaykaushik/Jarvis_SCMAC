"""LLM layer (provider-agnostic): ranks the rule-based shortlist, explains it from the fact sheet and
writes the pitch.

Providers live in engine/providers/ and all implement the same two calls:
    recommend(fact_sheet, shortlist_text) -> (RecommendationSet, raw_json, meta)
    chat(context, history, question) -> str
Gemini (google-genai SDK) is the default; Claude (Anthropic SDK) is the alternative.
Retrieval never happens here: the model only sees what the retriever and scorer hand it.
"""
import os
import re
from typing import List, Optional, Protocol, Tuple

from pydantic import BaseModel

import config
from engine.scorer import ScoredProduct


class Recommendation(BaseModel):
    rank: int
    product_code: str
    product_name: str
    confidence: float
    why: List[str]
    pitch: str
    next_step: str
    objection_handling: str


class RecommendationSet(BaseModel):
    summary: str
    recommendations: List[Recommendation]


class LLMError(RuntimeError):
    """Any provider failure (API error, quota, refusal, invalid output). The pipeline falls back to offline mode."""


class LLMProvider(Protocol):
    name: str
    model: str

    def recommend(self, fact_sheet: str, shortlist_text: str) -> Tuple[RecommendationSet, str, dict]: ...

    def chat(self, context: str, history: List[dict], question: str) -> str: ...

    def complete(self, system: str, prompt: str, temperature: float = 0.6) -> str: ...


SYSTEM_PROMPT = """You are a next-best-product assistant for relationship managers and sales executives at an Indian retail bank.

You receive one customer's fact sheet, built from the bank's own records, and a shortlist of products that the bank's eligibility rules allow for this customer, each with a 0-100 propensity score and the customer signals that matched.

Recommend up to 3 products, chosen only from the shortlist, ranked by fit. Treat the scores as a guide; you may re-rank when the facts justify it, and say why in the summary.

For each product:
- product_code: exactly as given in the shortlist.
- why: 2-4 short bullets. Each cites one specific fact from the fact sheet or the matched signals, with the number written exactly as it appears there. Do not calculate new numbers or add facts that are not given.
- pitch: 2-3 sentences the executive can say to the customer, addressing them directly and linking the product's benefits to their situation. Do not promise approval, rates or returns.
- next_step: one concrete action for the executive.
- objection_handling: the most likely customer objection and a one-sentence response (under 40 words).
- confidence: a number from 0 to 1 for how well the product fits.

summary: one sentence on the customer's situation and the main opportunity.

Use Indian money notation as in the fact sheet (₹, L for lakh, Cr for crore). If the customer shows credit stress (low CIBIL, high FOIR, falling balances), favour savings and protection products and do not push credit.

Reply with JSON only, matching the given schema."""

CHAT_PROMPT = """You are an assistant helping a bank sales executive prepare for a conversation with one customer. Answer questions using only the customer fact sheet, the product shortlist and the recommendations below. If the answer is not in them, say so. Keep answers short and practical (under 120 words unless asked for more). Use Indian money notation (₹, L, Cr).

{context}"""


def build_user_prompt(fact_sheet: str, shortlist_text: str) -> str:
    return f"CUSTOMER FACT SHEET\n{fact_sheet}\n\nPRODUCT SHORTLIST\n{shortlist_text}"


def shortlist_block(shortlist: List[ScoredProduct], ineligible: List[ScoredProduct] = ()) -> str:
    out = []
    for s in shortlist:
        p = s.product
        out.append(
            f"[{s.code}] {s.name} (score {s.score}/100)\n"
            f"  Matched signals: {'; '.join(s.reasons) or 'none'}\n"
            f"  Description: {p['description']}\n"
            f"  Benefits: {'; '.join(p['benefits'])}\n"
            f"  Fees: {p['fees']}\n"
            f"  Suggested next step: {p['next_step']}")
    if ineligible:
        out.append("Not eligible (do not recommend): " + "; ".join(
            f"{s.name} ({s.failed_rules[0]})" for s in ineligible if s.failed_rules))
    return "\n".join(out)


# ---- provider registry -------------------------------------------------------
PROVIDERS = {"gemini": "Google Gemini", "claude": "Anthropic Claude"}
_KEY_ENV = {"gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "claude": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}


def credentials_available(provider: str = config.LLM_PROVIDER, api_key: Optional[str] = None) -> bool:
    return bool(api_key or any(os.getenv(v) for v in _KEY_ENV.get(provider, ())))


def get_provider(provider: str = config.LLM_PROVIDER, api_key: Optional[str] = None,
                 model: Optional[str] = None, fallback_models: Optional[List[str]] = None) -> LLMProvider:
    """Factory. Imports lazily so only the chosen provider's SDK must be installed."""
    if provider == "gemini":
        from engine.providers.gemini_provider import GeminiProvider
        return GeminiProvider(api_key=api_key, model=model or config.GEMINI_MODEL, fallback_models=fallback_models)
    if provider == "claude":
        from engine.providers.claude_provider import ClaudeProvider
        return ClaudeProvider(api_key=api_key, model=model or config.CLAUDE_MODEL)
    raise ValueError(f"Unknown LLM provider '{provider}'. Choose from {list(PROVIDERS)}")


# ---- grounding check ---------------------------------------------------------
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def ungrounded_numbers(texts: List[str], context: str) -> List[str]:
    """Numbers in `texts` that never appear in the context (a cheap hallucination check)."""
    known = {n.replace(",", "") for n in _NUM.findall(context)}
    bad = []
    for t in texts:
        for n in _NUM.findall(t):
            if n.replace(",", "") not in known:
                bad.append(f"'{n}' in: {t}")
    return bad
