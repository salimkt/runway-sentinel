# Runway Sentinel

**A LangGraph multi-agent system that warns a CEO 13 weeks ahead when cash will get tight, explains why, and proposes the cheapest fix. A human approves the plan before the brief goes out.**

![CI](https://github.com/salimkt/runway-sentinel/actions/workflows/ci.yml/badge.svg)

- **Live demo:** https://salimkt.github.io/runway-sentinel/ (GitHub Pages frontend, FastAPI + LangGraph backend on Render). It opens in *Offline demo* mode, which needs no key; choose Gemini or Claude and paste your own API key to run it with a model.
- **Stack:** LangGraph · LangChain tools · Gemini / Claude / Ollama / vLLM · FastAPI · SQLite checkpoints · vanilla JS + Chart.js · pytest · GitHub Actions

![Approval screen](docs/screenshots/1-approval.png)

---

## The problem

Running out of cash is the classic way growing companies fail. It rarely happens because the business is bad. It happens because of **timing**:

- a large customer quietly stretches payment by six weeks,
- annual renewals and a tax payment land in the same week,
- a hiring plan approved in a good quarter starts hitting payroll just as collections dip.

Finance teams answer this with a **13-week direct cash forecast**. In most growth-stage companies it lives in a spreadsheet that an analyst rebuilds by hand every week. It is often stale by the time the CEO reads it, and it says *what* the balance will be but not *why* or *what to do*.

Runway Sentinel turns that weekly ritual into an agent workflow:

1. Build the 13-week forecast from AR, AP, payroll, the hiring plan, recurring items and the weighted pipeline.
2. Detect a breach of the cash covenant (minimum-cash level).
3. Attribute it to concrete drivers such as *"Northwind Retail receipts due by week 3 now expected later: $840,000"*.
4. Simulate every corrective lever and choose the **cheapest set that clears the covenant**: chase receivables, defer payables, cut discretionary spend, freeze hiring, and only then draw on the credit line.
5. **Stop and ask the CEO.** They can approve, reject, or untick actions they won't take, and the planner re-plans without them.
6. Write a short CEO brief that uses only verified numbers.

### ROI framing (illustrative)

| Lever | What changes | Order of magnitude |
|---|---|---|
| Analyst time | Weekly forecast rebuild of ~1 day becomes a review of ~1 hour | 300+ hours a year of FP&A time freed |
| Earlier warning | Breach seen 3 to 7 weeks out, not when it lands | Time to negotiate vendor deferrals or escalate collections. Both are free; an emergency bridge is not. |
| Cheaper financing | Revolver used only for the residual gap | In the `ap_cluster` sample, a $750k draw costs about $20.6k of interest. In `late_whale`, a collections call clears the breach for $0. |
| Governance | Every recommendation is simulated, approved and checkpointed | An audit trail of who approved which cash actions |

These numbers are illustrative, based on the synthetic sample company. They are not claims about any real business.

---

## Architecture

```mermaid
flowchart TD
    UI["Web UI<br/>(GitHub Pages / FastAPI static)"] -- "POST /api/runs<br/>X-LLM-API-Key header" --> API["FastAPI"]
    API -- "Ctx(llm) runtime context<br/>(key never in state)" --> G

    subgraph G["LangGraph StateGraph (SQLite checkpointer)"]
        P["planner<br/>LLM structured output → which specialists"] --> F["forecaster<br/>tool: cash_forecast"]
        F -- "Send() fan-out" --> R["receivables<br/>tool: receivables_review"]
        F -- "Send() fan-out" --> PY["payables<br/>tool: payables_review"]
        F -- "Send() fan-out" --> W["workforce<br/>tool: workforce_review"]
        R --> RA["risk_assessor<br/>breach week, drivers, RAG level"]
        PY --> RA
        W --> RA
        RA --> AP["action_planner<br/>tool: action_plan (simulates levers)"]
        AP --> H{{"human_approval<br/>interrupt()"}}
        H -- approve --> B["brief_writer<br/>LLM + grounding check"]
        H -- "revise (exclude actions)" --> AP
        H -- reject --> E((END))
        B --> E
    end

    T[("Deterministic cash engine<br/>forecast.py")] -.-> F & R & PY & W & AP
```

**Design decisions**

- **LLMs reason, tools compute.** Every dollar figure comes from the deterministic engine in [`forecast.py`](runway_sentinel/forecast.py), exposed as LangChain `@tool`s in [`tools.py`](runway_sentinel/tools.py). The LLM routes the question (planner) and writes the narrative (brief). This makes the output auditable and the eval set exact.
- **Grounding guardrail.** Before an LLM-written brief is accepted, every `$` figure in it is checked against the facts passed to the model (`ungrounded_numbers`). Any invented number triggers a fallback to a deterministic template, and the UI shows a warning.
- **Human in the loop with `interrupt()`.** The graph pauses at `human_approval` and is resumed with `Command(resume=...)`. A *revise* decision loops back to the action planner with the rejected levers excluded.
- **Checkpointing.** `SqliteSaver` persists each run's state per `thread_id`, so an approval can arrive hours later, even after a server restart (see `test_checkpoint_survives_process_restart`).
- **Parallel specialists.** The planner chooses specialists, and `Send()` fans them out in parallel. Their findings merge through a reducer.
- **Bring-your-own-key.** The client sends its API key in the `X-LLM-API-Key` header. The server builds a chat model for that request and passes it through LangGraph's **runtime context** (`context_schema=Ctx`), not through state. The key is therefore never written to the checkpoint DB, which `test_client_key_never_persisted` asserts. The server holds no LLM secrets at all, so the public demo is safe to host.
- **Graceful degradation.** If the LLM fails (bad key, wrong model id, outage), the planner falls back to keyword routing and the brief to a template. The numbers stay correct.

### Model switch

| `provider` | Model (default) | Key |
|---|---|---|
| `gemini` (default) | `gemini-3.7-flash` (`GEMINI_MODEL`) | Client's key in the `X-LLM-API-Key` header |
| `claude` | `claude-opus-5-5` (`CLAUDE_MODEL`) | Client's key in the `X-LLM-API-Key` header |
| `openai_compat` | `qwen3:8b` on Ollama (`OPENAI_COMPAT_BASE_URL`, `OPENAI_COMPAT_MODEL`); also works with vLLM | Optional |
| `offline` | Deterministic routing and templates | None |

The provider and model can be chosen per request in the UI or API body. Server defaults are set by env vars (see [`.env.example`](.env.example)).

---

## Run it locally

```bash
git clone https://github.com/salimkt/runway-sentinel && cd runway-sentinel
make setup     # python3.12 venv + requirements
make run       # http://localhost:8000
```

Open http://localhost:8000, pick a scenario and click **Run analysis** (it starts in **Offline demo** mode; choose Gemini or Claude and paste a key to use a model). Approve, revise or reject the plan to get the CEO brief.

Using a local open model with Ollama:

```bash
ollama pull qwen3:8b
```

Then pick `openai_compat` through the API, or set `LLM_PROVIDER=openai_compat` before `make run`.

### API

```bash
curl -s -X POST localhost:8000/api/runs -H 'Content-Type: application/json' \
  -H "X-LLM-API-Key: $GEMINI_API_KEY" \
  -d '{"scenario":"late_whale","provider":"gemini"}'
```

The response includes `run_id` and `pending_approval`. Resume the run with:

```bash
curl -s -X POST localhost:8000/api/runs/<run_id>/approval -H 'Content-Type: application/json' \
  -H "X-LLM-API-Key: $GEMINI_API_KEY" \
  -d '{"decision":"approve","approver":"CEO","provider":"gemini"}'
```

Interactive docs are at `/docs`.

### Sample data

All data is synthetic: the fictional *Helios Analytics, Inc.* is a 60-person B2B SaaS company, generated by [`sample_data.py`](runway_sentinel/sample_data.py) into `data/<scenario>/`.

| Scenario | Story | Expected agent outcome |
|---|---|---|
| `healthy` | Steady burn, well above the $1M covenant | GREEN, no actions |
| `late_whale` | Largest customer pays ~7 weeks late | RED in week 3. Driver: Northwind Retail. Plan: escalate collections. |
| `ap_cluster` | Annual renewals and tax in the same week | RED in week 7. Driver: Stratus Cloud. Plan: defer payables, then revolver. |
| `burn_cliff` | 10-person hiring plan | AMBER in week 7. Driver: planned hires. Plan: cut discretionary spend, freeze hiring. |

---

## Evals and tests

```bash
make test   # 25 pytest tests: engine, graph (interrupt/revise/reject/checkpoint), API, key handling
make eval   # eval gate; exit code 1 if below threshold
```

[`evals/cases.json`](evals/cases.json) holds the labelled cases. For each scenario case the harness runs the full graph, including an optional CEO *revise*, and scores:

- risk level, breach week and top driver (exact),
- required and forbidden action kinds, whether the plan clears the covenant, and the maximum number of actions,
- **brief grounding**: no `$` figure that isn't in the facts,
- brief mentions the key driver.

Routing cases score the planner. The gate is **100% offline** in CI. Real-model runs are gated at **90%**:

```bash
GEMINI_API_KEY=... python -m runway_sentinel.evals --provider gemini
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs pytest and the offline gate on every push. It also runs the Gemini gate when a `GEMINI_API_KEY` repo secret is set, and uploads the JSON eval reports as artifacts.

---

## Deploy

**Backend on Render.** [`render.yaml`](render.yaml) is a Blueprint for a free-tier Python web service:

1. In Render, go to **New → Blueprint** and select this repo.
2. It runs `uvicorn runway_sentinel.api:app`, with a health check at `/api/health`.
3. `CORS_ORIGINS` is set to the GitHub Pages origin. No API keys are configured on the server.

**Frontend on GitHub Pages.** [`.github/workflows/pages.yml`](.github/workflows/pages.yml) publishes `web/` and writes `config.js` to point at the Render URL:

1. In the repo settings, set **Pages → Source** to **GitHub Actions**.
2. If the Render service URL differs from `https://runway-sentinel-api.onrender.com`, set the repo variable `RUNWAY_API_BASE`.

The free Render tier sleeps when idle, so the first request can take ~50 s. Checkpoints live in `/tmp` there and reset on redeploy; use a persistent disk or Postgres (`langgraph-checkpoint-postgres`) for real use.

---

## Screenshots

| Waiting for CEO approval | Approved plan and CEO brief |
|---|---|
| ![approval](docs/screenshots/1-approval.png) | ![brief](docs/screenshots/2-approved-brief.png) |

## Project layout

```
runway_sentinel/
  forecast.py      deterministic 13-week engine: lines, forecast, drivers, action simulation
  tools.py         LangChain @tools the agents call
  graph.py         LangGraph: planner, specialists, risk, actions, interrupt, brief, grounding
  llm.py           provider switch (Gemini / Claude / OpenAI-compatible / offline)
  api.py           FastAPI + static frontend
  evals.py         eval harness and CI gate
  sample_data.py   synthetic scenario generator
web/               static frontend (GitHub Pages)
evals/cases.json   labelled eval cases
tests/             pytest suite
```

## Limitations and next steps

- Single-entity, single-currency forecast; no FX or intercompany.
- Customer lateness is a per-customer average. A next step is a learned payment-delay model per invoice.
- Data is loaded from CSVs. Real use would connect accounting and bank feeds through MCP or an ETL layer.
- Gemini model ids change often. If the default doesn't work for your key, set the *Model id* field.

## License

MIT
