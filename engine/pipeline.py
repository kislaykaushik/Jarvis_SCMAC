"""End-to-end pipeline: retrieve -> score -> (LLM rank + explain | offline template) -> validate."""
import csv
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import config
from engine.llm import (SYSTEM_PROMPT, LLMError, LLMProvider, Recommendation, RecommendationSet,
                        credentials_available, get_provider, shortlist_block, ungrounded_numbers)
from engine.retriever import CustomerContext, Retriever
from engine.scorer import ScoredProduct, Scorer


@dataclass
class RecommendationResult:
    customer_id: str
    context: CustomerContext
    all_scores: List[ScoredProduct]
    shortlist: List[ScoredProduct]
    recommendations: List[Recommendation]
    summary: str
    mode: str                                   # "llm" or "offline"
    warnings: List[str] = field(default_factory=list)
    latency_s: float = 0.0
    llm_meta: dict = field(default_factory=dict)
    llm_raw: str = ""

    @property
    def prompt_context(self) -> str:
        """Context reused for follow-up questions."""
        recs = "\n".join(f"{r.rank}. {r.product_name}: {' | '.join(r.why)}" for r in self.recommendations)
        ineligible = [s for s in self.all_scores if not s.eligible]
        return (f"CUSTOMER FACT SHEET\n{self.context.fact_sheet}\n\nPRODUCT SHORTLIST\n"
                f"{shortlist_block(self.shortlist, ineligible)}\n\nCURRENT RECOMMENDATIONS\n{recs}")


class Recommender:
    def __init__(self, use_llm: bool = True, provider: str = config.LLM_PROVIDER, api_key: Optional[str] = None,
                 retriever: Retriever = None, scorer: Scorer = None, llm: Optional[LLMProvider] = None):
        self.retriever = retriever or Retriever()
        self.scorer = scorer or Scorer()
        self.llm: Optional[LLMProvider] = llm
        if self.llm is None and use_llm and credentials_available(provider, api_key):
            self.llm = get_provider(provider, api_key)

    @property
    def mode(self) -> str:
        return "llm" if self.llm else "offline"

    def recommend(self, customer_id: str) -> RecommendationResult:
        t0 = time.time()
        ctx = self.retriever.get_context(customer_id)
        if ctx is None:
            raise KeyError(f"Customer {customer_id} not found")
        all_scores = self.scorer.score_all(ctx.features)
        shortlist = [s for s in all_scores if s.eligible and s.reasons][:config.SHORTLIST_SIZE]
        res = RecommendationResult(customer_id, ctx, all_scores, shortlist, [], "", self.mode)
        if not shortlist:
            res.summary = "No eligible products for this customer under current rules."
        elif self.llm:
            try:
                self._llm_recommend(res)
            except LLMError as e:
                res.warnings.append(f"LLM unavailable, showing rule-based output: {e}")
                res.mode = "offline"
                self._offline_recommend(res)
        else:
            self._offline_recommend(res)
        res.latency_s = round(time.time() - t0, 2)
        return res

    # ---- LLM path ----------------------------------------------------------
    def _llm_recommend(self, res: RecommendationResult):
        ineligible = [s for s in res.all_scores if not s.eligible]
        text = shortlist_block(res.shortlist, ineligible)
        parsed, raw, meta = self._cached_llm_call(res.context.fact_sheet, text)
        res.llm_raw, res.llm_meta = raw, meta
        allowed = {s.code: s for s in res.shortlist}
        recs, seen = [], set()
        for r in sorted(parsed.recommendations, key=lambda r: r.rank):
            if r.product_code not in allowed:
                res.warnings.append(f"Dropped {r.product_code}: not on the shortlist")
                continue
            if r.product_code in seen:
                continue
            seen.add(r.product_code)
            r.product_name = allowed[r.product_code].name
            r.confidence = max(0.0, min(1.0, float(r.confidence)))
            recs.append(r)
        recs = recs[:config.TOP_K]
        for i, r in enumerate(recs, 1):
            r.rank = i
        if not recs:
            raise LLMError("no valid products in model output")
        context = res.context.fact_sheet + "\n" + text
        res.warnings += [f"Unverified number {b}" for b in ungrounded_numbers([w for r in recs for w in r.why], context)]
        res.recommendations, res.summary = recs, parsed.summary

    def _cached_llm_call(self, fact_sheet: str, shortlist_text: str):
        """Disk cache keyed on provider, model, prompt and context: repeat views cost no quota."""
        key = hashlib.sha256("".join([self.llm.name, self.llm.model, SYSTEM_PROMPT, fact_sheet,
                                           shortlist_text]).encode("utf-8")).hexdigest()[:24]
        path = config.LLM_CACHE_DIR / f"{key}.json"
        if config.LLM_CACHE and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return RecommendationSet.model_validate_json(data["raw"]), data["raw"], {**data["meta"], "cached": True}
        parsed, raw, meta = self.llm.recommend(fact_sheet, shortlist_text)
        if config.LLM_CACHE:
            config.LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"raw": raw, "meta": meta}), encoding="utf-8")
        return parsed, raw, meta

    # ---- offline path (no API key / API error) -----------------------------
    def _offline_recommend(self, res: RecommendationResult):
        f = res.context.features
        recs = []
        for i, s in enumerate(res.shortlist[:config.TOP_K], 1):
            p = s.product
            why = s.reasons[:4] or [p["description"]]
            seen = "; ".join(r[0].lower() + r[1:] for r in s.reasons[:2])
            pitch = (f"Based on what we see in your account ({seen}), our {p['name']} is a strong fit. "
                     f"It comes with {p['benefits'][0]} and {p['benefits'][1].rstrip('.')}.")
            recs.append(Recommendation(
                rank=i, product_code=s.code, product_name=s.name, confidence=round(s.score / 100, 2), why=why,
                pitch=pitch, next_step=p["next_step"],
                objection_handling=f"\"What does it cost?\" - {p['fees']}."))
        top = res.shortlist[0]
        res.recommendations = recs
        res.summary = (f"{f['segment']} customer, age {int(f['age'])}; strongest rule-based opportunity is "
                       f"{top.name} (score {top.score}/100).")

    # ---- follow-up questions -----------------------------------------------
    def ask(self, result: RecommendationResult, history: List[dict], question: str) -> str:
        if not self.llm:
            return "Follow-up questions need an LLM. Add a Gemini (or Claude) API key in the sidebar to enable chat."
        try:
            return self.llm.chat(result.prompt_context, history, question)
        except LLMError as e:
            return f"LLM error: {e}"


def log_feedback(customer_id: str, product_code: str, action: str, mode: str, path=config.FEEDBACK_PATH):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "customer_id", "product_code", "action", "mode"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), customer_id, product_code, action, mode])
