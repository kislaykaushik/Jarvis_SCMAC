"""Gemini provider: google-genai SDK with JSON-mode structured output (response_schema from the Pydantic model).

Free-tier keys have tight quotas and popular models are often overloaded, so:
  - the SDK retries transient errors once (HttpRetryOptions),
  - on 503 / 429 / 404 the provider moves to the next model in GEMINI_FALLBACK_MODELS,
  - the pipeline caches results on disk and falls back to offline mode if every model fails.
"""
import threading
import time
from typing import Dict, List, Optional, Tuple

import httpx

from google import genai
from google.genai import errors, types
from pydantic import ValidationError

import config
from engine.llm import CHAT_PROMPT, SYSTEM_PROMPT, LLMError, RecommendationSet, build_user_prompt


FALLBACK_CODES = {404, 429, 500, 503}   # retired model, quota, server error, overloaded

# Models that recently failed are skipped for GEMINI_COOLDOWN_S (shared across sessions in this process),
# so a free-tier quota or overload costs one slow call, not one per click.
_COOLDOWN: Dict[str, float] = {}
_LOCK = threading.Lock()


def _cool(model: str):
    with _LOCK:
        _COOLDOWN[model] = time.time() + config.GEMINI_COOLDOWN_S


def _available(models: List[str]) -> List[str]:
    now = time.time()
    with _LOCK:
        ok = [m for m in models if _COOLDOWN.get(m, 0) <= now]
    return ok or models[-1:]          # everything cooling down: still try the last-resort model


def _describe(e: errors.APIError) -> str:
    code = getattr(e, "code", None)
    if code == 429:
        return "quota exhausted (free tier limit)"
    if code == 503:
        return "model overloaded"
    return f"error {code}: {str(getattr(e, 'message', e))[:150]}"


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: Optional[str] = None, model: str = config.GEMINI_MODEL,
                 fallback_models: Optional[List[str]] = None):
        # Without api_key the SDK reads GEMINI_API_KEY / GOOGLE_API_KEY from the environment.
        http = types.HttpOptions(timeout=config.GEMINI_TIMEOUT_S * 1000, retry_options=types.HttpRetryOptions(
            attempts=2, initial_delay=1.0, max_delay=3.0, http_status_codes=[500, 503]))
        self.client = genai.Client(api_key=api_key, http_options=http) if api_key else genai.Client(http_options=http)
        self.model = model
        fallbacks = config.GEMINI_FALLBACK_MODELS if fallback_models is None else fallback_models
        self.models = [model] + [m for m in fallbacks if m != model]

    def _generate(self, contents, cfg):
        """Call the first model that answers; returns (response, model_used, notes about skipped models)."""
        notes = [f"{m}: cooling down" for m in self.models if m not in _available(self.models)]
        for m in _available(self.models):
            try:
                return self.client.models.generate_content(model=m, contents=contents, config=cfg), m, notes
            except errors.APIError as e:
                if getattr(e, "code", None) not in FALLBACK_CODES:
                    raise LLMError(f"Gemini {m}: {_describe(e)}") from e
                notes.append(f"{m}: {_describe(e)}")
            except (httpx.TimeoutException, httpx.TransportError) as e:
                notes.append(f"{m}: {type(e).__name__}")
            _cool(m)
        raise LLMError("All Gemini models failed - " + "; ".join(notes))

    @staticmethod
    def thinking():
        b = config.GEMINI_THINKING_BUDGET
        return None if b < 0 else types.ThinkingConfig(thinking_budget=b)

    def recommend(self, fact_sheet: str, shortlist_text: str) -> Tuple[RecommendationSet, str, dict]:
        cfg = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RecommendationSet,
            temperature=0.3,
            max_output_tokens=config.LLM_MAX_TOKENS,
            thinking_config=self.thinking(),
        )
        response, used, notes = self._generate(build_user_prompt(fact_sheet, shortlist_text), cfg)
        raw = response.text or ""
        finish = str(response.candidates[0].finish_reason) if response.candidates else "NO_CANDIDATES"
        if not raw:
            raise LLMError(f"Gemini returned no text (finish_reason={finish}).")
        try:
            parsed = RecommendationSet.model_validate_json(raw)
        except ValidationError as e:
            raise LLMError(f"Model output failed schema validation: {e.error_count()} error(s)") from e
        usage = response.usage_metadata
        meta = {"provider": self.name, "model": used, "skipped_models": notes, "finish_reason": finish,
                "input_tokens": getattr(usage, "prompt_token_count", None),
                "output_tokens": getattr(usage, "candidates_token_count", None)}
        return parsed, raw, meta

    def chat(self, context: str, history: List[dict], question: str) -> str:
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                  parts=[types.Part(text=m["content"])]) for m in history]
        contents.append(types.Content(role="user", parts=[types.Part(text=question)]))
        cfg = types.GenerateContentConfig(system_instruction=CHAT_PROMPT.format(context=context),
                                          temperature=0.4, max_output_tokens=4096, thinking_config=self.thinking())
        response, _, _ = self._generate(contents, cfg)
        return (response.text or "").strip() or "(no answer returned)"

    def complete(self, system: str, prompt: str, temperature: float = 0.6) -> str:
        """Plain text generation (used by the Outreach Studio)."""
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                          max_output_tokens=4096, thinking_config=self.thinking())
        response, _, _ = self._generate(prompt, cfg)
        return (response.text or "").strip()
