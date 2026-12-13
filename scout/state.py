"""LangGraph state schema.

Every field has one writer (or a reducer) and a clear purpose. Values are plain
dicts/lists/strings so the checkpointer can serialise them without custom types.
"""
import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- Input & clarification (Steps 1-2) ------------------------------------
    request: dict  # HiringRequest.model_dump(); refined as answers arrive
    require_plan_approval: bool  # enables the optional 2nd pause
    request_clear: bool  # routing flag set by check_request
    clarify_round: int  # how many times we have paused to ask questions
    pending_questions: list[str]  # questions shown to the user at the pause
    qa_log: Annotated[list[dict], operator.add]  # [{"question","answer"}], appended on resume

    # ---- Planning & fetching (Step 3) -----------------------------------------
    plan: dict  # SearchPlan.model_dump()
    plan_approved: bool
    plan_rounds: int  # user edits to the plan so far
    postings: list[dict]  # de-duplicated postings (replaced on each fetch)
    fetched_raw: int  # postings returned by the API before de-duplication
    relevant_count: int  # postings whose title matches the plan (routing input)
    api_reported_total: int  # biggest "total matching ads" the API reported
    broaden_level: int  # broadening retries used (0, 1 or 2)

    # ---- Analysis (Step 4) ----------------------------------------------------
    candidates: list[dict]  # relevant postings with a uid, capped; split into batches
    batch_results: Annotated[list[dict], operator.add]  # fan-in from parallel Send workers
    metrics: dict  # MarketMetrics.model_dump()
    sample_sources: list[dict]  # up to 10 postings shown as evidence in the brief

    # ---- Output (Step 5) ------------------------------------------------------
    brief: dict  # MarketBrief.model_dump()
    brief_markdown: str

    # ---- Cross-cutting --------------------------------------------------------
    assumptions: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]  # non-fatal problems -> run notes
    fetch_log: Annotated[list[str], operator.add]
    fatal_error: str  # set when no sensible brief can be produced; routes to write_brief
