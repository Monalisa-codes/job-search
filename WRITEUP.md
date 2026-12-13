# Talent Market Scout Agent: Write-up

## Architecture
An explicit LangGraph `StateGraph` with a typed `ScoutState` (plain dicts, append-reducers for `qa_log`, `batch_results`, `assumptions`, `errors`).
Flow: `intake → check_request → [ask_user ⟲] → plan_search → [approve_plan] → fetch_postings ⟲ broaden_search → prepare_batches → analyse_batch ×N (Send) → merge_analysis → write_brief`.

Both routing decisions are conditional edges in the graph: *request clear?* (`route_clarity`) and *enough postings?* (`route_after_fetch`, max 2 broadenings). I kept routing out of the nodes so the graph itself is the readable spec of the agent's behaviour.

The key design choice is the **LLM/Python split**. The LLM reads text (relevance, skills, wording, outlook); Python computes every number (median/quartiles, pay-disclosure share, employer counts, recency, skill counts) and assigns evidence counts and confidence tags. The model cannot inflate its own confidence, invent a skill (lead skills are validated against measured skills), or invent a number, so every figure traces back to postings. The jobs API is a `@tool` using `content_and_artifact`: the model decides which searches to run, while the full postings travel as artifacts and never enter its context.

## Human-in-the-loop
`ask_user` calls `interrupt()` with the questions; the `MemorySaver` checkpoint stores state per `thread_id`. The CLI/UI shows the questions and resumes with `Command(resume=answers)`. The node re-executes from the top on resume (so nothing with side effects precedes the interrupt), the answers join `qa_log`, and the graph loops to `check_request`, which re-evaluates them. Vague answers are bounded: at most 2 rounds, then the agent proceeds with a recorded assumption. A second optional pause lets the user approve or edit the search plan before any API call.

## Failure modes (honest assessment)
- **Truncated descriptions.** Adzuna returns snippets, so skill counts are lower bounds and skills listed late are missed. Skill *shares* are therefore underestimates.
- **Title-based relevance.** Postings with unusual titles are never fetched/kept; the LLM check removes false positives but cannot recover false negatives.
- **Outlook is demand-only.** With no candidate-supply data, "Hard to fill" is an informed proxy from volume, employer competition and pay spread, not a measurement. The LLM chooses the rating, so it is the least reproducible part of the brief.
- **Salary unit detection is heuristic** (per-currency thresholds). A genuinely low annual salary could be misread as monthly; conversions are counted in the run notes so the user can audit them.
- **Pay coverage is thin in some markets** (often a minority of postings), so salary bands can rest on small samples; the confidence tag reflects this and no band is produced below 5 postings.
- **Same-job duplicates** across employers/recruiters can survive de-duplication (different company strings), slightly inflating demand.
- **In-memory persistence.** A server restart loses paused threads and remembered preferences.
- **Tested with fakes.** Unit and graph-flow tests use a fake LLM and jobs API. *(Add here anything you observe in your two real runs, e.g. a query where broadening produced off-target titles.)*

## What's next
1. Persistent checkpointer/store (SQLite/Postgres) so pauses and preferences survive restarts.
2. Fuller descriptions via a publisher feed that permits it, for better skill coverage; and a second source to cross-check volume and pay.
3. Add supply-side signals (e.g. labour-force statistics) so the hiring outlook is evidence-based, not inferred.
4. An evaluation set of roles/locations with LLM-as-judge plus numeric spot-checks (brief figures vs recomputed from raw postings) to catch regressions.
5. Embedding-based title matching to recover false negatives, and fuzzy company de-duplication.
6. Stream node progress and partial results to the UI; cost/latency tracking per run.
