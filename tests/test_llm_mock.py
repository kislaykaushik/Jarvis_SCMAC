"""LLM path tests against mocked providers (no network, no keys needed).

Gemini: the SDK call is replaced by a fake; checks config (JSON mode + schema), validation, 429 fallback, cache.
Claude: the HTTP transport is mocked; checks model, fallbacks beta, schema, effort.
Both: invented products dropped, confidence clipped, ungrounded numbers flagged.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from google.genai import errors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from engine.pipeline import Recommender  # noqa: E402
from engine.providers.claude_provider import ClaudeProvider  # noqa: E402
from engine.providers.gemini_provider import GeminiProvider  # noqa: E402
from tests.test_personas import persona_ids  # noqa: E402


@pytest.fixture(autouse=True)
def no_cache(monkeypatch, tmp_path):
    from engine.providers import gemini_provider
    gemini_provider._COOLDOWN.clear()
    monkeypatch.setattr(config, "LLM_CACHE", False)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / "cache")


def fake_payload(prompt: str) -> str:
    first_code = prompt.split("PRODUCT SHORTLIST")[1].split("[")[1].split("]")[0]
    return json.dumps({"summary": "Test summary.", "recommendations": [
        {"rank": 1, "product_code": first_code, "product_name": "x", "confidence": 1.4,
         "why": ["Matched fact", "Invented figure ₹99,99,999"], "pitch": "Pitch.", "next_step": "Call.",
         "objection_handling": "Fees - waived."},
        {"rank": 2, "product_code": "MADE_UP", "product_name": "Fake", "confidence": 0.5,
         "why": ["x"], "pitch": "p", "next_step": "n", "objection_handling": "o"}]})


def assert_validated(res):
    assert res.mode == "llm"
    assert [r.product_code for r in res.recommendations] == [res.shortlist[0].code]   # MADE_UP dropped
    assert res.recommendations[0].confidence == 1.0                                     # clipped
    assert res.recommendations[0].product_name == res.shortlist[0].name                 # name from catalogue
    assert any("MADE_UP" in w for w in res.warnings)
    assert any("99,99,999" in w for w in res.warnings)                                  # ungrounded number


# ---------------- Gemini ----------------
class FakeModels:
    def __init__(self, fail_code=None):
        self.calls, self.fail_code = [], fail_code

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.fail_code:
            raise errors.ClientError(self.fail_code, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        return SimpleNamespace(text=fake_payload(contents), candidates=[SimpleNamespace(finish_reason="STOP")],
                               usage_metadata=SimpleNamespace(prompt_token_count=900, candidates_token_count=150))


def gemini_recommender(fail_code=None):
    gp = GeminiProvider(api_key="test-key")
    gp.client = SimpleNamespace(models=FakeModels(fail_code))
    return Recommender(llm=gp), gp.client.models


def test_gemini_request_and_validation():
    rec, fake = gemini_recommender()
    res = rec.recommend(persona_ids()[0][0])
    call = fake.calls[0]
    assert call["model"] == config.GEMINI_MODEL
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_schema is not None
    assert "next-best-product" in call["config"].system_instruction
    assert res.llm_meta["provider"] == "gemini"
    assert_validated(res)


def test_gemini_quota_error_falls_back_to_offline():
    rec, _ = gemini_recommender(fail_code=429)
    res = rec.recommend(persona_ids()[0][0])
    assert res.mode == "offline" and res.recommendations
    assert any("quota" in w.lower() for w in res.warnings)


def test_llm_cache_avoids_second_call(monkeypatch):
    monkeypatch.setattr(config, "LLM_CACHE", True)
    rec, fake = gemini_recommender()
    cid = persona_ids()[0][0]
    rec.recommend(cid)
    res2 = rec.recommend(cid)
    assert len(fake.calls) == 1 and res2.llm_meta.get("cached") is True


# ---------------- Claude ----------------
CAPTURED = {}


def _claude_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    CAPTURED["body"], CAPTURED["headers"] = body, dict(request.headers)
    return httpx.Response(200, json={
        "id": "msg_test", "type": "message", "role": "assistant", "model": config.CLAUDE_MODEL,
        "content": [{"type": "text", "text": fake_payload(body["messages"][0]["content"])}],
        "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 200}})


def test_claude_request_and_validation():
    cp = ClaudeProvider(api_key="test-key")
    cp.client = anthropic.Anthropic(api_key="test-key",
                                    http_client=httpx.Client(transport=httpx.MockTransport(_claude_handler)))
    res = Recommender(llm=cp).recommend(persona_ids()[0][0])
    body, headers = CAPTURED["body"], CAPTURED["headers"]
    assert body["model"] == config.CLAUDE_MODEL
    assert body["fallbacks"] == "default"
    assert config.CLAUDE_FALLBACK_BETA in headers.get("anthropic-beta", "")
    assert body["output_config"]["effort"] == config.CLAUDE_EFFORT
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in body and "temperature" not in body
    assert_validated(res)


def test_failed_models_cool_down():
    rec, fake = gemini_recommender(fail_code=429)
    cid = persona_ids()[0][0]
    rec.recommend(cid)
    first = len(fake.calls)
    rec.recommend(cid)
    assert first == len(rec.llm.models) and len(fake.calls) - first == 1   # only the last-resort model retried
