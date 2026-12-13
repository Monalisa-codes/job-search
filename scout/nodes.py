"""Graph nodes and routing functions.

Node = a step that reads state and returns a partial state update.
Router = a plain function used by add_conditional_edges to choose the next node.
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import config as cfg
from . import prompts
from .analytics import CURRENCY_BY_COUNTRY, compute_metrics, compute_salary_stats, fx_rate
from .brief import build_brief, build_empty_brief, render_markdown
from .llm import LLMError, get_llm, structured_invoke
from .models import (
    BatchAnalysis, BriefDraft, ClarityCheck, HiringRequest, MarketMetrics, SalaryStats, SearchPlan,
)
from .postings import dedupe, is_relevant
from .tools import ADZUNA_COUNTRIES, search_jobs


def _j(obj) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


def _user_id(config: RunnableConfig) -> str:
    return ((config or {}).get("configurable") or {}).get("user_id", "default")


# =============================================================================
# Step 1 - Intake
# =============================================================================


def intake(state: dict, config: RunnableConfig, *, store: BaseStore) -> dict:
    """Validate the request, initialise counters, load remembered preferences (long-term memory)."""
    req = HiringRequest.model_validate(state.get("request") or {})
    req.role, req.location = req.role.strip(), req.location.strip()
    notes: list[str] = []
    if store is not None and not req.currency:
        item = store.get(("preferences", _user_id(config)), "currency")
        if item and item.value.get("currency"):
            req.currency = item.value["currency"]
            notes.append(f"Used your remembered currency preference: {req.currency}.")
    return {
        "request": req.model_dump(),
        "clarify_round": 0, "plan_rounds": 0, "broaden_level": 0,
        "assumptions": notes,
    }


# =============================================================================
# Step 2 - Clarify (decision 1 + human-in-the-loop pause)
# =============================================================================


def check_request(state: dict) -> dict:
    req = HiringRequest.model_validate(state["request"])
    rnd = state.get("clarify_round", 0)

    # Cheap deterministic check first: missing role/location needs no LLM to detect.
    if rnd == 0 and (not req.role or not req.location):
        qs = []
        if not req.role:
            qs.append("What role are you hiring for (e.g. Data Analyst, Registered Nurse)?")
        if not req.location:
            qs.append("Which location should I search (a city, state or country)?")
        return {"request_clear": False, "pending_questions": qs}

    payload = {
        "request": req.model_dump(), "qa_log": state.get("qa_log", []),
        "clarify_rounds_used": rnd, "clarify_rounds_remaining": max(cfg.MAX_CLARIFY_ROUNDS - rnd, 0),
    }
    try:
        out = structured_invoke(ClarityCheck, [SystemMessage(prompts.CLARITY_SYSTEM), HumanMessage(_j(payload))])
    except LLMError as e:
        # Graceful degradation: don't block the user on our own failure.
        return {
            "request_clear": True, "pending_questions": [],
            "errors": [f"Clarity check unavailable ({e}); proceeded with the request as given."],
            "assumptions": ["Request was not checked for ambiguity (LLM unavailable)."],
        }

    refined = out.refined_request
    for f in ("seniority", "work_mode", "currency", "details"):  # never lose optional fields
        if getattr(refined, f) is None:
            setattr(refined, f, getattr(req, f))

    questions = [q.strip() for q in out.questions if q.strip()][:3]
    is_clear = out.is_clear or not questions
    update: dict = {"request": refined.model_dump(), "assumptions": out.assumptions}

    if not is_clear and rnd >= cfg.MAX_CLARIFY_ROUNDS:
        # Vague answers & no rounds left: proceed, but say so loudly in the brief.
        is_clear = True
        update["assumptions"] = out.assumptions + [
            f"Clarification limit reached; proceeded with the most likely interpretation: "
            f"role='{refined.role}', location='{refined.location}'."
        ]
    if is_clear and (not refined.role.strip() or not refined.location.strip()):
        update["fatal_error"] = "A role and a location are both required, and they were not provided."

    update.update(request_clear=is_clear, pending_questions=[] if is_clear else questions)
    return update


def ask_user(state: dict) -> dict:
    """PAUSE. interrupt() suspends the graph (state is saved by the checkpointer) and surfaces
    the questions to the caller. When the caller resumes with Command(resume=answers), this node
    re-runs from the top, interrupt() returns the answers, and execution continues.
    Nothing with side effects happens before the interrupt."""
    questions = state.get("pending_questions", [])
    raw = interrupt({"type": "clarification", "questions": questions})

    if isinstance(raw, dict):
        raw = raw.get("answers", list(raw.values()))
    if isinstance(raw, str):
        raw = [raw]
    answers = [str(a).strip() for a in (raw or [])]
    if len(answers) == len(questions):
        qa = [{"question": q, "answer": a or "(no answer)"} for q, a in zip(questions, answers)]
    else:  # mismatched shape: keep everything the user typed, attached to all questions
        qa = [{"question": " / ".join(questions), "answer": " | ".join(answers) or "(no answer)"}]
    return {"qa_log": qa, "clarify_round": state.get("clarify_round", 0) + 1, "pending_questions": []}


def route_clarity(state: dict) -> str:
    if state.get("fatal_error"):
        return "write_brief"
    return "plan_search" if state.get("request_clear") else "ask_user"


# =============================================================================
# Step 3 - Plan, (optional 2nd pause), fetch, broaden
# =============================================================================


def plan_search(state: dict) -> dict:
    req = HiringRequest.model_validate(state["request"])
    try:
        plan = structured_invoke(SearchPlan, [SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(_j(req.model_dump()))])
        extra: dict = {}
    except LLMError as e:
        plan = SearchPlan(title_variants=[req.role], where=req.location, country_code="us",
                          rationale="Fallback plan (LLM unavailable)")
        extra = {"errors": [f"Planning LLM unavailable ({e}); used a default plan (country assumed: us)."]}

    plan.country_code = plan.country_code.lower().strip()
    plan.title_variants = list(dict.fromkeys(v.strip() for v in plan.title_variants if v.strip()))[:6] or [req.role]
    plan.max_days_old = max(1, min(plan.max_days_old, 90))
    plan.target_postings = max(20, min(plan.target_postings, 500))
    update = {"plan": plan.model_dump(), "plan_approved": False, **extra}
    if plan.country_code not in ADZUNA_COUNTRIES:
        update["fatal_error"] = (
            f"The jobs API has no coverage for country code '{plan.country_code}'. "
            f"Supported: {', '.join(sorted(ADZUNA_COUNTRIES))}."
        )
    return update


def route_after_plan(state: dict) -> str:
    if state.get("fatal_error"):
        return "write_brief"
    return "approve_plan" if state.get("require_plan_approval") else "fetch_postings"


def _parse_decision(raw) -> tuple[bool, str]:
    """-> (approved, feedback_text)"""
    if raw is True:
        return True, ""
    if isinstance(raw, dict):
        if raw.get("approved") is True:
            return True, ""
        raw = raw.get("feedback") or raw.get("edits") or ""
    text = str(raw or "").strip()
    return text.lower() in {"", "ok", "okay", "yes", "y", "approve", "approved", "looks good", "go"}, text


def approve_plan(state: dict) -> dict:
    """OPTIONAL 2nd PAUSE: the user approves the plan or describes edits in plain English."""
    plan = state["plan"]
    raw = interrupt({"type": "plan_approval", "plan": plan,
                     "instructions": "Reply 'ok' to approve, or describe the changes you want."})
    approved, feedback = _parse_decision(raw)
    if approved:
        return {"plan_approved": True}

    rounds = state.get("plan_rounds", 0) + 1
    try:
        new_plan = structured_invoke(SearchPlan, [
            SystemMessage(prompts.PLAN_SYSTEM + "\nRevise the existing plan according to the user's feedback. Keep what they did not mention."),
            HumanMessage(_j({"current_plan": plan, "user_feedback": feedback, "request": state["request"]})),
        ])
        new_plan.country_code = new_plan.country_code.lower().strip()
        update = {"plan": new_plan.model_dump(), "assumptions": [f"Search plan edited by the user: '{feedback}'."]}
        if new_plan.country_code not in ADZUNA_COUNTRIES:
            update["fatal_error"] = f"No jobs coverage for country code '{new_plan.country_code}'."
    except LLMError as e:
        update = {"errors": [f"Could not apply plan edit ({e}); kept the previous plan."]}
    return {**update, "plan_approved": False, "plan_rounds": rounds}


def route_after_approval(state: dict) -> str:
    if state.get("fatal_error"):
        return "write_brief"
    if state.get("plan_approved") or state.get("plan_rounds", 0) >= cfg.MAX_PLAN_EDIT_ROUNDS:
        return "fetch_postings"
    return "approve_plan"  # show the revised plan for another look


def _run_tool_call(tc: dict) -> tuple[dict, list[dict]]:
    """Execute one tool call; always returns (summary, postings), never raises."""
    try:
        msg = search_jobs.invoke(tc)  # ToolCall dict in -> ToolMessage out (content + artifact)
        summary = json.loads(msg.content) if isinstance(msg.content, str) else {}
        return summary, list(msg.artifact or [])
    except Exception as e:  # bad args from the model, unexpected tool failure
        return {"error": f"tool call failed: {type(e).__name__}: {str(e)[:150]}"}, []


def fetch_postings(state: dict) -> dict:
    """Tool-calling loop: the model decides which calls to make; we execute them and collect the
    full postings from the tool *artifact* so they never enter the LLM context."""
    plan = SearchPlan.model_validate(state["plan"])
    existing = state.get("postings", [])
    level = state.get("broaden_level", 0)

    brief = {"search_plan": plan.model_dump(), "unique_postings_already_collected": len(existing),
             "broadening_level": level, "max_tool_calls": cfg.MAX_TOOL_CALLS_PER_FETCH}
    messages = [SystemMessage(prompts.FETCH_SYSTEM), HumanMessage(_j(brief))]

    new_postings: list[dict] = []
    log: list[str] = []
    errors: list[str] = []
    totals: list[int] = []
    calls, fatal = 0, ""

    def record(summary: dict, postings: list[dict]) -> None:
        nonlocal fatal
        new_postings.extend(postings)
        if summary.get("total_matching_in_market"):
            totals.append(int(summary["total_matching_in_market"]))
        tag = f"search_jobs(what='{summary.get('query')}', where='{summary.get('where')}', page={summary.get('page')})"
        if summary.get("error"):
            log.append(f"{tag} -> ERROR: {summary['error']}")
            errors.append(f"Jobs API: {summary['error']}")
            if summary.get("fatal"):
                fatal = summary["error"]
        else:
            log.append(f"{tag} -> {summary.get('returned')} postings")

    try:
        llm = get_llm().bind_tools([search_jobs])
        for _ in range(cfg.MAX_TOOL_ROUNDS):
            ai = llm.invoke(messages)
            messages.append(ai)
            if not ai.tool_calls or fatal:
                break
            for tc in ai.tool_calls:
                if calls >= cfg.MAX_TOOL_CALLS_PER_FETCH:
                    messages.append(ToolMessage(content=_j({"error": "tool-call budget exhausted"}), tool_call_id=tc["id"]))
                    continue
                calls += 1
                summary, postings = _run_tool_call(tc)
                record(summary, postings)
                messages.append(ToolMessage(content=_j(summary), tool_call_id=tc["id"]))
    except Exception as e:
        errors.append(f"Tool-calling model failed ({type(e).__name__}: {str(e)[:120]}).")

    # Fallback: if the model made no usable calls at all, run the plan directly.
    if calls == 0 and not fatal:
        log.append("Model made no tool calls; running the plan directly.")
        for i, title in enumerate(plan.title_variants[: cfg.MAX_TOOL_CALLS_PER_FETCH]):
            tc = {"name": "search_jobs", "id": f"direct-{level}-{i}", "type": "tool_call",
                  "args": {"what": title, "where": plan.where, "country": plan.country_code,
                           "max_days_old": plan.max_days_old, "title_only": plan.title_only}}
            summary, postings = _run_tool_call(tc)
            record(summary, postings)
            if fatal:
                break

    merged, _removed = dedupe(existing + new_postings)
    for p in merged:
        p["kw_relevant"] = is_relevant(p, plan.title_variants)
    relevant = sum(p["kw_relevant"] for p in merged)

    update = {
        "postings": merged, "relevant_count": relevant,
        "fetched_raw": state.get("fetched_raw", 0) + len(new_postings),
        "api_reported_total": max([state.get("api_reported_total", 0)] + totals),
        "fetch_log": log, "errors": errors,
    }
    if fatal:
        update["fatal_error"] = f"{fatal}. No postings could be retrieved."
    return update


def route_after_fetch(state: dict) -> str:
    """DECISION 2: enough postings? If not, broaden and fetch again (max 2), then carry on."""
    if state.get("fatal_error"):
        return "write_brief"
    rel = state.get("relevant_count", 0)
    if rel >= cfg.MIN_RELEVANT_POSTINGS:
        return "prepare_batches"
    if state.get("broaden_level", 0) < cfg.MAX_SEARCH_RETRIES:
        return "broaden_search"
    return "prepare_batches" if rel > 0 else "write_brief"  # retries used up


def broaden_search(state: dict) -> dict:
    level = state.get("broaden_level", 0) + 1
    plan = SearchPlan.model_validate(state["plan"])
    try:
        new = structured_invoke(SearchPlan, [
            SystemMessage(prompts.BROADEN_SYSTEM),
            HumanMessage(_j({"broadening_level": level, "current_plan": plan.model_dump(),
                             "relevant_postings_found": state.get("relevant_count", 0),
                             "needed": cfg.MIN_RELEVANT_POSTINGS})),
        ])
        new.country_code = plan.country_code  # never change country when broadening
        new.title_variants = list(dict.fromkeys(plan.title_variants + new.title_variants))[:8]
    except LLMError:
        new = plan.model_copy(update={"title_only": False, "max_days_old": min(plan.max_days_old * 2, 90)})
        if level >= 2:
            new.max_days_old = 90
            new.where = ""  # last resort: whole country
            new.rationale = "Deterministic fallback: widened to the whole country."
    new.max_days_old = max(1, min(new.max_days_old, 90))
    note = (f"Search broadened (retry {level}/{cfg.MAX_SEARCH_RETRIES}) after only {state.get('relevant_count', 0)} "
            f"relevant postings: where='{new.where or 'whole country'}', last {new.max_days_old} days, "
            f"titles={new.title_variants}.")
    return {"plan": new.model_dump(), "broaden_level": level, "assumptions": [note], "fetch_log": [note]}


# =============================================================================
# Step 4 - Analyse (parallel batches via Send)
# =============================================================================


def prepare_batches(state: dict) -> dict:
    cands = [p for p in state.get("postings", []) if p.get("kw_relevant")]
    cands.sort(key=lambda p: p.get("created") or "", reverse=True)  # keep the freshest if we must cap
    extra: dict = {}
    if len(cands) > cfg.MAX_POSTINGS_ANALYSED:
        extra["errors"] = [f"{len(cands)} relevant postings found; analysed the most recent {cfg.MAX_POSTINGS_ANALYSED} (cap)."]
        cands = cands[: cfg.MAX_POSTINGS_ANALYSED]
    for i, p in enumerate(cands):
        p["uid"] = str(i)
    return {"candidates": cands, **extra}


def dispatch_batches(state: dict) -> list[Send]:
    """Fan out: one parallel `analyse_batch` worker per slice of BATCH_SIZE postings."""
    cands = state["candidates"]
    size = cfg.BATCH_SIZE
    return [Send("analyse_batch", {"batch": cands[i: i + size], "batch_index": n, "role": state["request"]["role"]})
            for n, i in enumerate(range(0, len(cands), size))]


def analyse_batch(payload: dict) -> dict:
    """Worker: the LLM tags each posting with relevance + skills. Failure of one batch never kills the run."""
    batch, idx, role = payload["batch"], payload["batch_index"], payload["role"]
    text = "\n\n".join(f"[{p['uid']}] {p['title']} | {p['company']} | {p['location']}\n{p['description'][:500]}" for p in batch)
    valid = {p["uid"] for p in batch}
    try:
        out = structured_invoke(BatchAnalysis, [SystemMessage(prompts.ANALYSE_SYSTEM.format(role=role)), HumanMessage(text)])
        tags = {t.uid: {"relevant": t.relevant, "skills": t.skills[:12]} for t in out.postings if t.uid in valid}
        return {"batch_results": [{"batch_index": idx, "ok": True, "tags": tags}]}
    except LLMError as e:
        return {"batch_results": [{"batch_index": idx, "ok": False, "tags": {}}],
                "errors": [f"Analysis batch {idx} failed ({str(e)[:120]}); its postings were kept for pay/volume but have no skill data."]}


def merge_analysis(state: dict) -> dict:
    """Fan-in: merge batch tags, then compute ALL numbers deterministically in Python."""
    cands = state["candidates"]
    plan = state["plan"]
    tags: dict = {}
    for r in state.get("batch_results", []):
        if r.get("ok"):
            tags.update(r["tags"])

    final, skills_by = [], {}
    for p in cands:
        t = tags.get(p["uid"])
        if t is None:  # batch failed / LLM skipped it: keep it (title matched), no skill data
            final.append(p)
            continue
        if t["relevant"]:
            final.append(p)
            skills_by[p["uid"]] = t["skills"]

    local = CURRENCY_BY_COUNTRY.get(plan["country_code"], "USD")
    target = (state["request"].get("currency") or local).upper()
    rate, note = 1.0, None
    if target != local:
        rate, note = fx_rate(local, target)
        if rate is None:
            rate, target = 1.0, local
    salary = compute_salary_stats(final, local, rate=rate, target_currency=target, note=note)

    metrics = compute_metrics(
        fetched=state.get("fetched_raw", 0), unique=len(state.get("postings", [])),
        keyword_relevant=state.get("relevant_count", 0), final=final, skills_by_posting=skills_by,
        api_total=state.get("api_reported_total") or None, salary=salary,
    )
    sources = [{"title": p["title"], "company": p["company"], "location": p["location"], "url": p.get("url")} for p in final[:10]]
    return {"metrics": metrics.model_dump(), "sample_sources": sources}


# =============================================================================
# Step 5 - Write the brief
# =============================================================================


def write_brief(state: dict, config: RunnableConfig, *, store: BaseStore) -> dict:
    warnings = list(state.get("errors", []))
    metrics = MarketMetrics.model_validate(state["metrics"]) if state.get("metrics") else MarketMetrics(
        postings_fetched=state.get("fetched_raw", 0), postings_unique=len(state.get("postings", [])),
        postings_relevant=state.get("relevant_count", 0),
        salary=SalaryStats(currency=CURRENCY_BY_COUNTRY.get((state.get("plan") or {}).get("country_code", ""), "USD")),
    )

    if state.get("fatal_error") or metrics.postings_analysed == 0:
        reason = state.get("fatal_error") or "No relevant job postings were found for this role and location, even after broadening the search."
        brief = build_empty_brief(state, metrics, reason, warnings)
    else:
        thin = metrics.postings_analysed < cfg.MIN_RELEVANT_POSTINGS
        if thin:
            warnings.append(f"Only {metrics.postings_analysed} relevant postings were found (target {cfg.MIN_RELEVANT_POSTINGS}) after "
                            f"{state.get('broaden_level', 0)} broadening attempt(s). Treat all findings as directional.")
        warnings.append("Job descriptions from the API are truncated, so skill counts are lower bounds.")
        payload = {"request": state["request"], "title_variants": state["plan"]["title_variants"],
                   "thin_run": thin, "pay_unit": f"{metrics.salary.currency} per year", "metrics": metrics.model_dump()}
        try:
            draft = structured_invoke(BriefDraft, [SystemMessage(prompts.BRIEF_SYSTEM), HumanMessage(_j(payload))])
            brief = build_brief(state, metrics, draft, state.get("sample_sources", []), warnings)
        except LLMError as e:
            brief = build_empty_brief(state, metrics, f"Could not generate the brief text ({e}). Raw metrics are included.", warnings)

    # Long-term memory: remember the currency the user asked for.
    cur = state.get("request", {}).get("currency")
    if store is not None and cur:
        store.put(("preferences", _user_id(config)), "currency", {"currency": cur})

    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief)}
