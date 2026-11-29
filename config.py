"""Central configuration. Override any value with an environment variable."""
import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = Path(os.getenv("NBP_DB_PATH", DATA_DIR / "bank.db"))
PRODUCTS_PATH = DATA_DIR / "products.json"
FEEDBACK_PATH = DATA_DIR / "feedback.csv"

# Synthetic data
N_CUSTOMERS = int(os.getenv("NBP_N_CUSTOMERS", "5000"))
SEED = int(os.getenv("NBP_SEED", "42"))
HISTORY_MONTHS = 12
# "Today" for the synthetic world: fixed so runs are reproducible.
REF_DATE = date.fromisoformat(os.getenv("NBP_REF_DATE", "2026-11-01"))

# Recommendation engine
SHORTLIST_SIZE = 5
TOP_K = 3

# LLM
LLM_PROVIDER = os.getenv("NBP_PROVIDER", "gemini")           # "gemini" (default) or "claude"
LLM_MAX_TOKENS = 16000
LLM_CACHE_DIR = Path(os.getenv("NBP_LLM_CACHE_DIR", DATA_DIR / "llm_cache"))
LLM_CACHE = os.getenv("NBP_LLM_CACHE", "1") == "1"         # saves free-tier quota on repeat views

# Gemini (google-genai SDK). Key: GEMINI_API_KEY or GOOGLE_API_KEY
GEMINI_MODEL = os.getenv("NBP_GEMINI_MODEL", "gemini-3.8-flash")
# Thinking tokens per call: lower = faster. -1 = model default (dynamic, slow on free tier).
GEMINI_THINKING_BUDGET = int(os.getenv("NBP_GEMINI_THINKING", "512"))
# Tried in order when the primary model is overloaded (503), over quota (429) or retired (404).
GEMINI_FALLBACK_MODELS = [m for m in os.getenv("NBP_GEMINI_FALLBACKS", "gemini-3.5-flash,gemini-3.5-flash-lite").split(",") if m]

GEMINI_TIMEOUT_S = int(os.getenv("NBP_GEMINI_TIMEOUT", "45"))       # per model attempt
GEMINI_COOLDOWN_S = int(os.getenv("NBP_GEMINI_COOLDOWN", "300"))    # skip a model this long after 429/503/timeout
# RM Copilot agent: many short tool-calling turns, so the faster/less-congested models go first.
GEMINI_AGENT_MODELS = [m for m in os.getenv("NBP_GEMINI_AGENT_MODELS",
                                            "gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.8-flash").split(",") if m]

# Claude (Anthropic SDK). Key: ANTHROPIC_API_KEY
CLAUDE_MODEL = os.getenv("NBP_CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.getenv("NBP_CLAUDE_EFFORT", "low")       # low keeps latency down; raise for richer pitches
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
