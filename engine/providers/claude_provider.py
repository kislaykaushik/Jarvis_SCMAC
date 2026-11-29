"""Claude provider: Anthropic SDK, structured outputs (output_config.format) and server-side refusal fallbacks."""
from typing import List, Optional, Tuple

import anthropic
from pydantic import ValidationError

import config
from engine.llm import CHAT_PROMPT, SYSTEM_PROMPT, LLMError, RecommendationSet, build_user_prompt

# JSON schema sent in output_config.format; constrains the model's reply.
OUTPUT_FORMAT = {"type": "json_schema", "schema": anthropic.transform_schema(RecommendationSet.model_json_schema())}


def _text(response) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")


class ClaudeProvider:
    name = "claude"

    def __init__(self, api_key: Optional[str] = None, model: str = config.CLAUDE_MODEL,
                 effort: str = config.CLAUDE_EFFORT):
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model, self.effort = model, effort

    def _common(self, output_config=None):
        return dict(model=self.model, max_tokens=config.LLM_MAX_TOKENS,
                    betas=[config.CLAUDE_FALLBACK_BETA], fallbacks="default",
                    output_config={"effort": self.effort, **(output_config or {})})

    def recommend(self, fact_sheet: str, shortlist_text: str) -> Tuple[RecommendationSet, str, dict]:
        try:
            response = self.client.beta.messages.create(
                system=SYSTEM_PROMPT, messages=[{"role": "user", "content": build_user_prompt(fact_sheet, shortlist_text)}],
                **self._common({"format": OUTPUT_FORMAT}))
        except anthropic.APIError as e:
            raise LLMError(f"Claude API error: {e}") from e
        if response.stop_reason == "refusal":
            raise LLMError("The model declined this request.")
        if response.stop_reason == "max_tokens":
            raise LLMError("Output was cut off (max_tokens).")
        raw = _text(response)
        try:
            parsed = RecommendationSet.model_validate_json(raw)
        except ValidationError as e:
            raise LLMError(f"Model output failed schema validation: {e.error_count()} error(s)") from e
        meta = {"provider": self.name, "model": response.model, "stop_reason": response.stop_reason,
                "input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
        return parsed, raw, meta

    def chat(self, context: str, history: List[dict], question: str) -> str:
        messages = [{"role": m["role"], "content": m["content"]} for m in history] + \
                   [{"role": "user", "content": question}]
        try:
            response = self.client.beta.messages.create(
                system=CHAT_PROMPT.format(context=context), messages=messages, **self._common())
        except anthropic.APIError as e:
            raise LLMError(f"Claude API error: {e}") from e
        if response.stop_reason == "refusal":
            return "The model declined to answer this question."
        return _text(response).strip() or "(no answer returned)"

    def complete(self, system: str, prompt: str, temperature: float = 0.6) -> str:
        """Plain text generation (used by the Outreach Studio). Sampling params are not sent to current models."""
        try:
            response = self.client.beta.messages.create(
                system=system, messages=[{"role": "user", "content": prompt}], **self._common())
        except anthropic.APIError as e:
            raise LLMError(f"Claude API error: {e}") from e
        if response.stop_reason == "refusal":
            raise LLMError("The model declined this request.")
        return _text(response).strip()
