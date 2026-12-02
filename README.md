# PROJECT JARVIS — Agentic Banking Digital Twin

JARVIS is an AI decision-intelligence platform for an Indian retail bank. It builds a living **360° digital twin of every customer** from demographics, accounts, transactions, balances, investments, product holdings, behaviour, profitability, internal data and external macro/market intelligence. Two agents then work on those twins:

| Agent | Mission | What it produces |
|---|---|---|
| **Agent 1 · Customer Intelligence** | Understand and predict | Profiles; predictive scores (attrition, cross-sell, engagement, health, profitability, credit stress); **3-month forecasts** with 80% bands (CASA balance, AUM, inflows, outflows, revenue); risk and opportunity flags; product needs |
| **Agent 2 · Digital Twin & Decision** | Simulate and decide | What-if simulation under market, economic, interest-rate, behavioural and business scenarios; outcome comparison; Monte Carlo risk ranges; financial impact; **Next Best Actions** ranked by expected value |
| **JARVIS · Orchestrator** | Coordinate | Plans multi-step questions and chains both agents' tools (e.g. find at-risk customers → simulate → recommend actions) |

The goal is to move banking from reactive reports to **proactive, predictive, simulation-driven decisions**: prevent attrition, AUM erosion and revenue leakage, and grow retention, cross-sell, customer wealth and profitability.

**Design principle:** deterministic engines compute every number (ML model, forecasts, simulations, optimiser). The LLM agents (Google Gemini, free tier) plan, call tools, and explain. Without an API key, every analytics feature still works; only the chats need AI.

Plan document (earlier NBP phase): https://claude.ai/artifact/L5zPyffu9hmLMhvu3KREo6

---

## 1. Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
Expand-Archive data\bank.zip data                # ready-made database (196 MB unzipped), OR regenerate it:
.venv\Scripts\python data\generate_data.py      # ~30 s: 5,000 customers, 1.8M txns, AUM, macro, churn labels
.venv\Scripts\python -m pytest -q               # 22 tests, ~12 s
$env:GEMINI_API_KEY = "<your key>"              # optional - enables the agents and AI pitches
.venv\Scripts\streamlit run app.py              # http://localhost:8501
```

- The first page load builds every customer's twin: scoring, forecasting and model training take about 5 s. The result is cached after that.
- **Light/dark:** use the sidebar toggle. **Demo:** the sidebar's *Demo customers* list jumps to planted personas (e.g. Churn Risk, Wealth Drain).
- Never commit keys. Use the environment variable, or the sidebar field, which is kept for the session only.

---

## 2. The product (Streamlit app)

| Page | Owner | What you do there |
|---|---|---|
| **Command Center** | both | Deposits and AUM today vs 3-month forecast, profit, value at risk; macro strip (repo rate, CPI, Nifty, G-sec, competitor FD premium); risk × value matrix of every customer; proactive alerts; segment outlook |
| **Customer Twin** | Agent 1 + 2 | 360° header with risk/opportunity flags; predictive scores; **why** the attrition prediction (per-factor drivers); forecasts with bands; **Next Best Action** under any scenario; product needs with pitch (RAG); chat with Agent 1; raw JSON "under the hood" |
| **Risk Radar** | Agent 1 | Ranked lists for attrition (value at risk, top drivers), AUM erosion, deposit outflow, growth; model card |
| **Scenario Lab** | Agent 2 | Pick the whole book or one customer, then a preset or tuned shock (7 sliders). Book view: impact by segment, where the money goes, most-impacted customers with their best action, all-scenario comparison. Customer view: baseline vs scenario vs scenario + best action, 500-path Monte Carlo, ranked NBA table, every preset side by side |
| **Lead Finder** | Agent 2 | Best customers to call for a product (rules engine), CSV export |
| **Outreach Studio** | Agent 2 | Compliant WhatsApp / email / call script in English, Hindi or Hinglish |
| **JARVIS Agents** | all | Chat with the orchestrator, Agent 1 or Agent 2. Every tool call is shown with the agent that owns it |

---

## 3. Architecture

```mermaid
flowchart TB
  subgraph DATA["Data layer · SQLite knowledge base (synthetic)"]
    D1[customers · casa · balances · TDs · 1.8M transactions · products]
    D2[investments AUM history · monthly flows]
    D3[external: bureau, digital, life events · macro_indicators]
    D4[outcomes: historical churn labels]
    D5[(customer_360 = twin state, ~110 features)]
    D1 & D2 & D3 --> D5
  end
  subgraph A1["Agent 1 · Customer Intelligence (engine/intelligence.py)"]
    M[Attrition model<br/>LogReg, explainable]
    F[Forecasts 3m<br/>damped trend + bands]
    S[Scores & flags<br/>cross-sell, engagement, health, profit]
  end
  subgraph A2["Agent 2 · Digital Twin & Decision"]
    T[Scenario engine<br/>engine/twin.py]
    MC[Monte Carlo]
    N[NBA optimiser<br/>engine/nba.py]
  end
  subgraph AG["Agentic layer (engine/agents.py) · Gemini function calling"]
    J{{JARVIS orchestrator}}
    G1[Agent 1 tools ×7]
    G2[Agent 2 tools ×5]
    G3[Product & leads tools ×4]
  end
  D5 --> M & F & S
  D4 --> M
  M & F & S --> T --> MC
  T --> N
  J --> G1 & G2 & G3
  G1 --> A1
  G2 --> A2
  A1 & A2 --> UI[Streamlit: Command Center · Twin · Risk Radar · Scenario Lab · Agents]
```

**Modular and scalable:** every layer is a plain Python module with a narrow interface. The engines are vectorised over the whole book (scenario for 5,000 customers ≈ 0.03 s). Agents are prompt + tool lists, so adding an agent or tool is a few lines. The LLM provider sits behind one interface (Gemini default, Claude optional).

---

## 4. Agent 1 — Customer Intelligence

**Attrition model** (`train_attrition`): logistic regression on 12 standardised features, trained on historical churn labels (`outcomes`) with balanced classes. The intercept is then recalibrated to the true 7.1% base rate. **Holdout AUC ≈ 0.88.**
- Features: salary credits stopped, balance trend, complaints, app-login change, competitor-offer exposure, TD broken early, tenure, products held, AUM change, spend trend, digital engagement, age.
- **Explainability:** each prediction is decomposed into coefficient × standardised value per feature (red raises risk, green lowers it), shown on every twin and returned to the agents.

**Forecasts** (`engine/forecast.py`): damped linear trend on the last 6 months (φ = 0.85), level blended with the last actual, 80% band = 1.28 σ √h. Runs for CASA, AUM, inflows and outflows; revenue is projected from the forecast balances.

**Scores and flags:**

| Output | How |
|---|---|
| Value at risk | attrition probability × 3-year profit (CLV) |
| Health score | blend of retention, engagement, profitability percentile and balance outlook |
| Engagement | digital score, login trend, products held, complaints |
| Cross-sell | best eligible product score (rules in `products.json`) |
| Risk flags | high attrition, salary moved away, AUM erosion, deposit outflow, credit stress, TD maturity leakage, complaints |
| Opportunity flags | cross-sell, idle cash to invest, wealth growing, income rising, priority upgrade |

**Profitability** (per customer per month) = CASA × 3% + TD × 1.5% + AUM × 0.75% (annual margins ÷ 12) + card interchange + loan NII + insurance commission − cost to serve.

---

## 5. Agent 2 — Digital Twin & Decision

### 5.1 Scenario engine (`engine/twin.py`)

The starting point is Agent 1's baseline: the 3-month forecasts and the ML attrition probability. Shocks pass through behavioural **elasticities that depend on the customer's own profile** (risk appetite, age, equity share, current attrition risk). Every assumption is listed in `ELASTICITY` and shown in the app.

| Shock | Effect on the twin |
|---|---|
| Policy rate ±bps | CASA ↔ TD migration (rate-sensitive customers move more); debt-fund mark-to-market (duration 3); CASA margin widens with hikes |
| Equity market ±% | AUM marks to market by equity share; cautious investors panic-redeem in crashes; risk-takers move idle cash in during rallies |
| Inflation | Spend rises 0.8% per +1pp; small attrition pressure |
| Income shock | 60% passes into balances over 3 months |
| Competitor deposit premium | Deposit leakage, amplified for rate-sensitive and already at-risk customers |
| Salary-switch probability | Lost salary credits; strong attrition shift |

**Outputs per customer:** CASA, TD, AUM, deposits, attrition probability, 3-month revenue, relationship value (= revenue + retained profit × 2 years), leakage and redemptions.

**Presets (9):** Baseline, RBI hikes 50 bps, RBI cuts 50 bps, Equity crash −20%, Recession, Competitor rate war, Inflation spike, Bull market +15%, Salary-account migration.

**Monte Carlo:** 500 paths sampling elasticities, behaviour and the equity path, plus simulated churn. It reports P10/P50/P90 for deposits, AUM, revenue and value.

**Portfolio stress test:** the same function on all customers, aggregated by segment, with the most-impacted customers.

### 5.2 Next Best Action optimiser (`engine/nba.py`)

Each candidate action is simulated on the twin under the chosen scenario. Actions are ranked by:

```
net value = Δ bank value (revenue + retained profit) − cost + 0.15 × customer wealth gain
```

The wealth term encodes the brief's dual goal. Moving idle cash into funds can lower the bank's net interest income, but it is right for the customer and deepens the relationship.

| Action | When applicable |
|---|---|
| Priority retention call | attrition ≥ 15% or a deposit/salary threat |
| Preferential TD rate (+25 bps) | deposits ≥ ₹1L |
| Fee waiver + loyalty | attrition ≥ 10% |
| Salary-account upgrade | salaried and the salary is moving |
| Wealth advisory review | AUM ≥ ₹3L |
| Staggered SIP into equity | market down, not conservative, idle cash ≥ ₹1L |
| EMI relief / financial wellness | income shock or credit stress |
| Cross-sell best product | from the RAG/rules shortlist |

**Suitability:** no credit products under credit stress, or in a deep income shock with high FOIR. This is tested.

Each result reports attrition before → after, deposit/AUM/revenue deltas, cost, ROI multiple, bank value and customer wealth gain.

---

## 6. Agentic layer (`engine/agents.py`)

| Agent | Tools |
|---|---|
| Agent 1 | `get_customer_intelligence`, `find_at_risk_customers`, `find_growth_opportunities`, `get_book_kpis`, `get_attrition_model_card`, `get_macro_snapshot`, `search_customers` (+ product tools) |
| Agent 2 | `list_scenarios`, `simulate_customer_scenario`, `compare_scenarios_for_customer`, `recommend_next_best_actions`, `simulate_portfolio_scenario` (+ intelligence lookups) |
| JARVIS | all 16 tools; the prompt tells it to plan and chain them |

- Agents run on **Gemini automatic function calling** (google-genai SDK): the model picks tools, the SDK executes them, and the loop runs up to 8 calls per question. History, including tool turns, is kept for follow-ups.
- Tools are plain typed Python functions, so they are provider-neutral and could be exposed to a Claude agent or an MCP server unchanged.
- Measured live: "If competitors start a rate war, who should I call first?" → `find_at_risk_customers` → `simulate_customer_scenario` → `recommend_next_best_actions` → answer in about 4 s.

**Resilience (free tier):**
- Model fallback chain (`gemini-3.5-flash-lite` first for agents).
- 45 s timeout per attempt; models that fail with 429 or 503 cool down for 5 min.
- Disk cache for AI pitches.
- Without AI, everything except chat still works.

---

## 7. Data (`data/generate_data.py`, synthetic, seed 42, "today" = 2026-11-01, 12 months of history)

| Table | Content |
|---|---|
| `customers`, `casa_accounts`, `balance_history`, `term_deposits`, `transactions` (~1.8M), `products_held` | core banking |
| `investments` | monthly AUM path per investor (market returns on an equity/debt mix + SIPs − redemptions) |
| `monthly_flows` | inflow / outflow / net per customer-month |
| `external_features` | CIBIL, FOIR, outside loans, digital engagement, app logins (now vs prior), life event, risk profile, complaints, competitor-offer exposure, auto-purchase intent |
| `macro_indicators` | repo rate, CPI, Nifty index and returns, 10y G-sec, bank vs competitor 1y FD rate, unemployment, GDP growth |
| `outcomes` | `churned_next_3m`: the historical label the attrition model learns from |
| `customer_360` | ~110 twin-state features, incl. AUM, flows, salary-stop, login drop, profitability, CLV |

**Personas** (about 53% of customers), used for demos and tests:
- **Product personas:** affluent_traveller → Premium card; young_salaried → Rewards card; td_retiree → TD renewal; new_parent → Insurance; home_seeker → Home loan; idle_saver → SIP; credit_stressed → RD (never credit); car_intender → Car loan; hni → Wealth upgrade.
- **Risk personas:** **churn_risk** (salary moved away, balances draining, complaints; predicted attrition ≈ 99%) and **wealth_drain** (redeeming funds, AUM −23% in 3 months).

---

## 8. Project structure

```
app.py                     entry: navigation, sidebar (logo, demo customers, AI status, dark mode)
config.py                  settings (env-overridable)
engine/
  intelligence.py          Agent 1 engine: attrition model, forecasts, scores, flags, reports
  forecast.py              damped-trend forecasting with bands
  twin.py                  Agent 2 scenario engine, presets, Monte Carlo, portfolio impact
  nba.py                   Next Best Action optimiser + suitability
  agents.py                JARVIS / Agent 1 / Agent 2 tools and prompts
  agent.py                 Gemini function-calling agent loop (+ product/lead tools)
  retriever.py scorer.py pipeline.py llm.py providers/   RAG product recommender (NBP)
  portfolio.py outreach.py formatting.py
ui/   theme.py charts.py state.py pages/{home,customer,risk,scenario,leads,outreach,copilot}.py
data/ generate_data.py products.json bank.zip (bank.db zipped) bank.db(unzipped/generated)
tests/ test_jarvis.py test_personas.py test_llm_mock.py test_features.py
assets/ JARVIS logos (light/dark/icon)
tracker.md                 progress log, for resuming work
```

---

## 9. Tests (`pytest -q` → 22 passed)

| File | Covers |
|---|---|
| `test_jarvis.py` | Forecast direction and bands; attrition AUC ≥ 0.75 and persona separation; AUM-erosion flags; explainable drivers; baseline = forecast; scenario directions (hike → TD↑ CASA↓, crash → AUM↓, rate war → deposits↓ attrition↑); levers reduce risk; portfolio and Monte Carlo; NBA ranking, retention for churners, **no credit to stressed customers**; all agent tools |
| `test_personas.py` | Product hit rate (top-1 98%, top-3 100%); no unsafe credit |
| `test_llm_mock.py` | Gemini/Claude request shapes, validation, fallbacks, cache, cooldown |
| `test_features.py` | Leads, outreach compliance, product tools |

---

## 10. Configuration

`GEMINI_API_KEY` enables the agents. Other settings: `NBP_GEMINI_MODEL`, `NBP_GEMINI_AGENT_MODELS`, `NBP_GEMINI_THINKING` (512), `NBP_GEMINI_TIMEOUT` / `NBP_GEMINI_COOLDOWN`, `NBP_PROVIDER` (`gemini`/`claude`), `NBP_N_CUSTOMERS`, `NBP_SEED`, `NBP_REF_DATE`. All are in `config.py`.

---

## 11. Limitations and roadmap

- **Synthetic data:** elasticities and margins are documented assumptions. Production would calibrate them on past rate cycles, drawdowns and campaign responses.
- **Models:** move to gradient boosting plus SHAP; add survival models for time-to-churn; use hierarchical or seasonal forecasts (Prophet/ETS) and learn the forecast bands from backtests.
- **Feedback loop:** approved NBAs and pitch outcomes are already logged in `data/feedback.csv`. Next step: uplift models and contextual bandits to learn which action works for whom.
- **Platform:** move the twin state to a feature store with streaming updates; expose the tools over MCP or an API; add authentication, RBAC, audit logs and PII masking before any real data reaches an LLM.
