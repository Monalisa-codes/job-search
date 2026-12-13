# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph + LangChain** that turns a hiring request
(e.g. *"Data Analyst, Bangalore"*) into an evidence-backed **talent market brief**: how many jobs are
open, what they pay, which skills employers want, and how hard the role will be to hire.

It asks the user for clarification when the request is ambiguous (e.g. *"Engineer, Texas"*), pulls real
postings from the [Adzuna](https://developer.adzuna.com/) jobs API through a LangChain tool, analyses them in
parallel batches, and returns the brief as **JSON and Markdown**.

---

## Contents
1. [How it works](#how-it-works)
2. [Setup](#setup)
3. [Running it](#running-it)
4. [Design decisions](#design-decisions)
5. [Edge cases handled](#edge-cases-handled)
6. [Requirement checklist](#requirement-checklist)
7. [Project layout](#project-layout)
8. [Configuration](#configuration)
9. [Known limitations](#known-limitations)

---

## How it works

```mermaid
flowchart TD
    A([START]) --> B[intake<br/>validate request, load remembered prefs]
    B --> C[check_request<br/>LLM: is it clear?]
    C -->|ambiguous| D[/ask_user<br/>PAUSE: interrupt/]
    D -->|Command resume = answers| C
    C -->|clear| E[plan_search<br/>title variants, place, country, dates]
    E -->|optional| F[/approve_plan<br/>2nd PAUSE/]
    F --> G
    E --> G[fetch_postings<br/>model calls search_jobs tool<br/>+ dedupe + relevance]
    G -->|too few, retries left| H[broaden_search<br/>max 2 times]
    H --> G
    G -->|enough, or retries used up| I[prepare_batches]
    I -->|Send x N, in parallel| J[analyse_batch<br/>LLM: relevance + skills]
    J --> K[merge_analysis<br/>Python: salary, skills, employers, recency]
    K --> L[write_brief<br/>LLM wording + Python numbers]
    G -->|no postings / fatal error| L
    L --> M([END: brief.json + brief.md])
```

The two routing decisions the spec asks for are conditional edges **in the graph**, not hidden inside a node:

| Decision | Router | Outcomes |
|---|---|---|
| **Request clear?** | `route_clarity` | no → `ask_user` (pause, then re-check with answers) · yes → `plan_search` |
| **Enough postings?** | `route_after_fetch` | too few & retries left → `broaden_search` → fetch again · otherwise → analyse and say so in the brief |

### The graph state (`scout/state.py`)

| Field | Purpose | Written by |
|---|---|---|
| `request` | Typed hiring request (role, location, seniority, work mode, currency, details), refined as answers arrive | intake, check_request |
| `request_clear`, `pending_questions`, `clarify_round` | Drive decision 1 and the pause | check_request, ask_user |
| `qa_log` *(reducer: append)* | Every question asked and answer given → run notes | ask_user |
| `plan`, `plan_approved`, `plan_rounds` | Search plan and the optional approval pause | plan_search, approve_plan, broaden_search |
| `postings`, `fetched_raw`, `relevant_count`, `api_reported_total` | Deduplicated postings and the numbers decision 2 routes on | fetch_postings |
| `broaden_level` | How many broadening retries were used (cap: 2) | broaden_search |
| `candidates`, `batch_results` *(reducer: append)* | Postings to analyse; fan-in from the parallel `Send` workers | prepare_batches, analyse_batch |
| `metrics` | All computed numbers (`MarketMetrics`) | merge_analysis |
| `brief`, `brief_markdown` | The final output | write_brief |
| `assumptions`, `errors`, `fetch_log` *(reducers: append)* | Everything that must appear honestly in the run notes | many |
| `fatal_error` | Set when no sensible brief is possible; routes straight to `write_brief` | various |

State holds plain dicts (`model.model_dump()`), so the checkpointer serialises it without custom types.

### Human-in-the-loop (`scout/nodes.py: ask_user`)

1. `check_request` asks the LLM for a structured verdict (`ClarityCheck`): clear or not, 1–3 questions, and a refined request.
2. If unclear, the router sends the graph to `ask_user`, which calls **`interrupt({...questions...})`**. The graph
   stops and the checkpointer (`MemorySaver`) saves the state under the run's `thread_id`.
3. The caller (CLI or web UI) shows the questions, then resumes the *same thread* with
   **`Command(resume=[answers])`**. `ask_user` re-runs from the top, `interrupt()` now returns the answers,
   they are appended to `qa_log`, and the graph loops back to `check_request` to re-evaluate.
4. **Vague answers** are handled by that loop: the LLM may ask one narrower follow-up, but after
   `MAX_CLARIFY_ROUNDS = 2` the agent proceeds with the most likely interpretation and records it as an
   *assumption* in the brief, so it can never loop forever.

A **second, optional pause** (`approve_plan`, enabled with `--approve-plan` or the UI checkbox) lets the user approve or
edit the search plan in plain English before any API calls are made.

### Tool calling (`scout/tools.py`, `fetch_postings`)

`search_jobs` is a LangChain `@tool` bound to the model with `bind_tools`. **The model decides how to use it**:
one call per title variant, extra pages for variants that return a full page, an adjusted date range, and so on, within a
call budget. The tool uses `response_format="content_and_artifact"`: the model only sees a small summary
(counts, sample titles, errors), while the full postings travel in the tool *artifact* and never enter the LLM context.

### Analysis: who does what (`scout/analytics.py`)

| Task | Done by | Why |
|---|---|---|
| Is this posting really the requested role? Which skills does it name? | **LLM**, in parallel batches (`Send`) | needs language understanding |
| Median / middle-50% pay, share disclosing pay, top employers, recency, skill counts | **Python** | LLMs are unreliable at arithmetic; this makes every number traceable to postings |
| Summary text, insight wording, suggested title, outlook + reason | **LLM** (`BriefDraft`) | judgement and prose |
| Evidence counts, confidence tags, salary band, lead-skill validation | **Python**, after the LLM | the model cannot inflate its own confidence or invent skills |

* **Skills** are counted once per posting and spelling variants are merged (`Postgres`/`PostgreSQL`/`psql` → `PostgreSQL`) via an alias table.
* **Salary** only uses *employer-stated* pay (Adzuna flags its own ML estimates, which are excluded). Hourly and monthly figures are
  converted to annual with documented per-currency thresholds, obvious outliers (>8× off the median) are dropped, and pay is
  optionally converted to the user's requested currency with ECB rates (frankfurter.dev).
* **Batching:** relevant postings are split into batches of `BATCH_SIZE` (40) and analysed in parallel, so >200 postings never exceed the context window; results are merged.

### Confidence tags

| Tag | Rule | Meaning |
|---|---|---|
| **High** | ≥ 30 postings behind the insight | strong evidence, safe to share |
| **Medium** | 10–29 postings | share with a caveat |
| **Low** | < 10 postings | directional only |

Two caps apply: a run that ended with fewer than `MIN_RELEVANT_POSTINGS` (15) relevant postings can never produce *High*, and pay insights with a
wide spread ((p75−p25)/median > 0.8) are capped at *Medium* ("mixed evidence"). Rationale: 30 is the usual rule-of-thumb for a
stable median; below 10 a single employer posting several near-identical ads can dominate. The thresholds are constants in `scout/config.py`.

### Hiring outlook

One of **Favourable / Competitive / Hard to fill** with a one-line reason, chosen by the LLM from the computed metrics (volume, recency, number of
competing employers, skill profile, pay spread) using the rubric in the prompt. Adzuna only shows *demand*; there is no candidate-supply data,
so the outlook is a demand-side proxy and the model is told to say so.
*Deviation:* when there are zero analysable postings the brief says **"Insufficient data"** instead of inventing one of the three ratings.

---

## Setup

Requires Python 3.10+.

```bash
git clone <your-repo-url> && cd <repo>
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env          # macOS/Linux: cp .env.example .env
# then edit .env and fill in your keys
```

You need two keys:

* **LLM:** `ANTHROPIC_API_KEY` (default), or set `LLM_PROVIDER=openai|google_genai` + the matching key and `LLM_MODEL`
  (also `pip install langchain-openai` or `langchain-google-genai`).
* **Jobs data:** a free Adzuna key (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`) from <https://developer.adzuna.com/>.
  Free-tier limits are modest (roughly 25 calls/minute and ~250/day), which is why a per-run call budget exists.

`.env` is git-ignored. **Never commit it**, and don't commit the assessment PDF (also git-ignored).

## Running it

**Tests first (no keys needed):** these run the whole graph with a fake LLM and fake jobs API.
```bash
pytest -q
```

**CLI**
```bash
python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/01_clear_request
python run_cli.py --role "Engineer" --location "Texas" --out samples/02_ambiguous_request   # triggers the pause
python run_cli.py --role "Data Analyst" --location "Bangalore" --currency USD --approve-plan  # USD pay + plan approval pause
```
Add `--answer "..."` (repeatable) to pre-supply clarifying answers non-interactively.

**Web UI** (handles the pause with a form)
```bash
streamlit run app.py
```
To deploy: push to GitHub, create an app on [Streamlit Community Cloud](https://streamlit.io/cloud), and put the keys in its *Secrets*
(they are exposed as environment variables).

Sample runs are generated with the commands above; see [`samples/README.md`](samples/README.md).

---

## Design decisions

* **Why LLM + Python split?** Anything numeric is computed in code so each number traces to postings; the LLM handles language only, and its output is clamped (evidence counts, confidence, lead skills, salary band are all overwritten or validated in code).
* **Why `interrupt()` + checkpointer instead of a `while input()` loop?** The graph itself owns the pause: any frontend (CLI, web, API) can resume the same thread, and state survives between the two calls.
* **Why tool artifacts?** Keeps hundreds of job descriptions out of the model's context while still letting the model drive the searching.
* **Why `Send`?** Batches are independent, so they run in parallel and fan in through an append-reducer (`batch_results`).
* **Why a deterministic relevance filter *and* an LLM relevance flag?** The cheap title check is what decision 2 routes on (no LLM call per retry); the LLM check then removes false positives (e.g. "Data Engineer" for "Data Analyst") before any statistic is computed.
* **Why plain dicts in state?** Safe, stable checkpoint serialisation.
* **Long-term memory (bonus):** a LangGraph `InMemoryStore` remembers the currency a user asked for and reuses it next run (same `--user-id`). It is in-memory, so it resets when the process restarts; swap in a persistent store for production.

## Edge cases handled

| Situation | Behaviour |
|---|---|
| >200 postings | Split into batches of 40, analysed in parallel, merged; hard cap of 600 postings (noted in the brief) |
| Niche role / small location | Broadens up to 2 times (more titles, longer date range, wider place), then continues and flags *directional only*; High confidence is disabled |
| Zero postings | Honest empty brief ("Insufficient data") instead of invented numbers |
| Vague request / vague answer | Pause and ask (max 2 rounds), then proceed with explicit, recorded assumptions |
| Missing role or location | Deterministic questions without an LLM call |
| Hourly vs annual vs monthly pay | Normalised to annual, count reported in run notes |
| No salary at all / few salaries | Share disclosing pay reported; no salary band is given below 5 postings, with a note |
| API estimates masquerading as pay | Adzuna's predicted salaries are excluded |
| Rate limit (429), timeouts, 5xx | Exponential backoff + retries; failures are reported to the model and logged, never crash the run |
| Bad credentials / unsupported country | Detected, routed straight to a brief explaining why |
| Malformed LLM output | Retries with a corrective message, then optional fallback model; a failed analysis batch only loses that batch's skill data |
| Model makes no tool calls | The plan is executed directly as a fallback |

## Requirement checklist

| Requirement | Where |
|---|---|
| LangGraph `StateGraph` with typed state | `scout/state.py`, `scout/graph.py` |
| `interrupt()` + `Command(resume=...)` | `nodes.ask_user`, `runner.py`, `run_cli.py`, `app.py` |
| Checkpointer, resume on same thread | `MemorySaver` in `build_graph` |
| Conditional edges for both decisions | `route_clarity`, `route_after_fetch` |
| Tool calling (`@tool` bound to model) | `tools.search_jobs`, `nodes.fetch_postings` |
| Structured output via Pydantic | `models.py`, `llm.structured_invoke` |
| Minimal web UI handling the pause | `app.py` (Streamlit) |
| Second pause (approve/edit plan) | `nodes.approve_plan` |
| Parallel batches with `Send` | `dispatch_batches`, `analyse_batch` |
| Retries / fallback model | `llm.structured_invoke`, tool retry in `tools.py` |
| Long-term memory (bonus) | `InMemoryStore` in `intake` / `write_brief` |

## Project layout

```
app.py                 Streamlit UI (handles both pauses)
run_cli.py             command-line interface
scout/
  state.py             typed graph state
  models.py            Pydantic schemas (LLM outputs, metrics, brief)
  graph.py             nodes, edges, routing, checkpointer, store
  nodes.py             node + router functions
  tools.py             Adzuna search tool (retry/backoff, normalisation)
  analytics.py         salary, skills, metrics, confidence (pure Python)
  postings.py          dedupe, relevance, recency
  brief.py             assembles brief + renders Markdown
  prompts.py           all prompts
  llm.py               model factory + resilient structured output
  runner.py            run/resume helpers, output saving
tests/                 unit tests + end-to-end graph tests (no keys needed)
samples/               the two sample runs
WRITEUP.md             one-page write-up
```

## Configuration

All optional, via `.env` (see `.env.example`): `LLM_PROVIDER`, `LLM_MODEL`, `FALLBACK_LLM_*`, `MIN_RELEVANT_POSTINGS` (15), `BATCH_SIZE` (40),
`MAX_POSTINGS_ANALYSED` (600), `MAX_TOOL_CALLS_PER_FETCH` (8).

## Known limitations

* **Truncated descriptions:** Adzuna returns only a snippet of each description (a few hundred characters), so skill counts are lower bounds and skills mentioned late in a posting are missed. I do not scrape posting pages, as that conflicts with site terms.
* **Demand-only outlook:** there is no candidate-supply data; "Hard to fill" is inferred from demand signals and pay spread.
* **Relevance is title-based:** postings whose titles use unexpected wording can be missed; the LLM filter only removes false positives, it cannot find false negatives.
* **Salary unit heuristics:** hourly/monthly detection uses per-currency thresholds; unusual currencies fall back to defaults.
* **Adzuna coverage:** 19 countries; requests for other places (e.g. UAE) produce a clear "no coverage" brief.
* **Memory is in-process:** `MemorySaver`/`InMemoryStore` reset on restart (and a paused thread is lost if the server restarts).
* **Test coverage:** unit and graph-flow tests use a fake LLM and fake jobs API; behaviour against live data is documented in the write-up's failure-modes section.
