# Project Tracker — NBP RAG Prototype

Resume point for any session. Update after each step.

Plan doc: https://claude.ai/artifact/L5zPyffu9hmLMhvu3KREo6

## Environment
- Python 3.9 venv at `.venv` (`.venv\Scripts\python`)
- anthropic 0.125.0, streamlit 1.50, faker, pandas, numpy, pydantic
- LLM: `claude-opus-5-5` via `client.beta.messages.create` + `output_config.format` JSON schema (Pydantic-validated) + `fallbacks="default"`. No key → offline template mode.

## Status
- [x] venv + deps
- [x] requirements.txt, .gitignore, .env.example, config.py
- [x] data/products.json (catalogue + rules + weights)
- [x] data/generate_data.py → data/bank.db
- [x] engine/retriever.py (SQL + customer_360 + fact sheet)
- [x] engine/scorer.py (eligibility + propensity)
- [x] engine/llm.py (prompt, Claude call, validation, offline fallback)
- [x] engine/pipeline.py (recommend(customer_id))
- [x] app.py (Streamlit UI) — verified headlessly with streamlit AppTest (persona pick, search, feedback, chat)
- [x] tests/test_personas.py
- [x] README.md
- [x] End-to-end offline run verified; LLM path verified against mocked API (tests/test_llm_mock.py)
- [ ] LLM path with a real ANTHROPIC_API_KEY (not yet run — no key on this machine)

## Notes / decisions
- customer_360 is a materialised table built in generate_data.py (not a SQL view) — simpler, fast lookups.
- Extra table `balance_history` (monthly avg balance) used for balance_trend_pct.
- Planted personas + EXPECTED product map live in data/generate_data.py; persona column hidden from LLM.
- Shortlist = eligible products with >=1 matched signal, top 5 by score.
- Feature windows use calendar months (last 3 / prior 3), REF_DATE=2026-11-01.
- Persona rule hit-rate: top1 99%, top3 100%, 0 credit offers to credit_stressed (5k customers).
- Windows console: set PYTHONIOENCODING=utf-8 when printing ₹.
- Tests: `.venv\Scripts\python -m pytest -q` → 4 passed (~7s).

## Next ideas (not started)
- Run with a real key; tune prompt/effort; check latency < 5s.
- Recalibrate weights from data/feedback.csv.

## Phase 2 — Gemini + product UI (started 2026-11-23)
- [x] Provider abstraction: engine/llm.py (common) + engine/providers/{gemini,claude}_provider.py; Gemini default
- [x] Gemini model fallback chain (3.8-flash → 3.5-flash → 3.5-flash-lite) + SDK retry + disk cache (data/llm_cache)
- [x] Real Gemini run verified (key via env GEMINI_API_KEY; never commit it). Latency high (90s+) → tune thinking budget
- [x] Providers: generic complete(system, prompt) for outreach
- [x] engine/portfolio.py — score all customers × products (Lead Finder + dashboard)
- [x] engine/outreach.py — WhatsApp/email/call script drafts (LLM + template fallback)
- [x] engine/agent.py — RM Copilot: Gemini function calling over tools (search, profile, recommend, eligibility, leads, catalogue, portfolio)
- [x] UI: multipage (st.navigation) Overview · Customer 360 · Lead Finder · Outreach Studio · Copilot; card CSS, light/dark safe
- [x] Tests for portfolio/outreach/agent tools; README update
- Note: Claude Agent SDK not used — needs Claude models + Python ≥3.10 (machine has 3.9); agent loop runs on Gemini function calling.
- Gemini: timeouts (45s/attempt) + 5-min cooldown for failed models; thinking budget 512 (~13s/recommendation).
- Verified live: recommendation, follow-up chat, outreach (Hinglish), Copilot tool calls. Free tier hit 429 quota during testing → offline fallback worked.
- UI verified headlessly (AppTest) on all 5 pages; server boots (health 200). Visual polish not screenshot-checked.
- Tests: 12 passed.

## Next ideas
- Pre-warm cache for demo personas before a presentation (open each once with AI on).
- Learn weights from feedback.csv; add Claude tool-use path for the Copilot if a Claude key is available.

## Phase 3 — sidebar / theme fix (2026-11-24)
- Root cause: any [theme] key in .streamlit/config.toml makes a single "Custom Theme" and removes Light/Dark → removed; indigo accent now via CSS (ui/theme.py).
- Sidebar: st.logo (assets/logo_light|dark.svg + logo_icon.svg), demo customers, AI engine status + settings popover, Dark mode toggle.
- Dark mode toggle writes Streamlit's localStorage theme key (stActiveTheme-<path>-v1) for all page paths and reloads; cid kept via ?cid=.
- Overview charts → sorted Altair horizontal bars with readable value labels.
- Verified in Chrome: light + dark, Overview + Customer 360. Tests: 12 passed.

## Phase 4 — PROJECT JARVIS: Agentic Banking Digital Twin (started 2026-11-27)
Goal: 360° customer digital twin + Agent 1 (Customer Intelligence: scores, 3-month forecasts) + Agent 2 (Digital Twin & Decision: scenario simulation, NBA).
- [x] Data: investments/aum_history, monthly_flows, macro_indicators, outcomes (churn labels), profitability features, personas churn_risk + wealth_drain
- [x] engine/forecast.py — damped-trend 3-month forecasts with bands (vectorised)
- [x] engine/intelligence.py — Agent 1 analytics: attrition model (LogReg, explainable), scores, forecasts, profile
- [x] engine/twin.py — scenario engine (rates, equity, inflation, income, competitor, behaviour), Monte Carlo, portfolio stress
- [x] engine/nba.py — action catalogue, suitability, expected-value optimiser
- [x] engine/agents.py — Agent 1, Agent 2, JARVIS orchestrator (Gemini function calling)
- [x] UI: Command Center · Customer Twin · Scenario Lab · Risk Radar · Lead Finder · Outreach · JARVIS chat; JARVIS branding
- [x] Tests + README
- Data regenerated: 12 personas (new churn_risk, wealth_drain), 1,615 investors, churn label rate 7.1%, macro 12m.
- Attrition model: LogReg balanced + intercept recalibration; holdout AUC 0.878. churn_risk avg prob 0.99, wealth_drain 0.27.
- Engine load (scores+forecasts for 5k) ~4.4s → cache_resource in UI.
- Scenarios (9 presets) portfolio sim ~0.03s each. NBA objective = bank value + 0.15 × customer wealth gain (documented).
- Agents: engine/agents.py (JARVIS 16 tools, Agent 1: 7 + product tools, Agent 2: 5 + lookups); live test: 3 chained tools, 3.8s.
- UI pages: Command Center, Customer Twin (6 tabs), Risk Radar, Scenario Lab, Lead Finder, Outreach, JARVIS Agents; logo → JARVIS.
- Fixed: duplicate city/occupation columns (engine/portfolio SQL); risk matrix sends only 6 cols to browser.
- Verified in Chrome (DOM + screenshots): Command Center, Customer Twin (forecasts), Scenario Lab, JARVIS briefing (3 tool calls). No exceptions.
- Tests: 22 passed. requirements: + scikit-learn.
- Known: Chrome screenshot capture intermittently times out on heavy pages (page itself healthy).

## Git (2026-11-29)
- Own repo initialised in Project_SCMAC (branch main), commit 8b66b17, remote origin = github.com/kislaykaushik/Jarvis_SCMAC.
- Pushed to origin/main on 2026-11-29 (user authenticated interactively).

- 2026-12-02: added data/bank.zip (bank.db zipped, 44.5 MB; raw db 196 MB exceeds GitHub 100 MB limit, stays gitignored). README quick start has the unzip step.
