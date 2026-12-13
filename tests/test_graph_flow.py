"""End-to-end graph tests with a fake LLM and fake jobs fetch: no API keys or network needed.

They prove the graph wiring: the clarify pause + resume, skipping the pause, the
broaden-and-retry loop (max 2), the zero-data path, and the optional plan-approval pause.
"""
import json
import re
from datetime import datetime, timezone

import pytest
from langgraph.types import Command

from scout import nodes
from scout.graph import build_graph
from scout.models import (
    BatchAnalysis, BriefDraft, ClarityCheck, HiringRequest, InsightDraft, PostingTags, SearchPlan,
)
from scout.runner import run_until_pause_or_end

CFG = {"configurable": {"thread_id": "t1", "user_id": "tester"}, "recursion_limit": 60}


def make_postings(n):
    now = datetime.now(timezone.utc).isoformat()
    return [{"id": str(i), "title": "Software Engineer", "company": f"Company {i % 5}", "location": "Austin, Texas",
             "description": "Python PostgreSQL AWS", "salary_min": 100000 + i * 1000, "salary_max": 120000 + i * 1000,
             "salary_predicted": False, "created": now, "url": f"https://example.com/{i}", "kw_relevant": True}
            for i in range(n)]


def fake_structured(schema, messages):
    last = messages[-1].content
    if schema is ClarityCheck:
        payload = json.loads(last)
        req = payload["request"]
        if req["role"] == "Engineer" and not payload["qa_log"]:
            return ClarityCheck(is_clear=False, questions=["Which kind of engineer?", "Whole state or one city?"],
                                refined_request=HiringRequest(**req))
        if payload["qa_log"]:
            req = {**req, "role": "Software Engineer"}
        return ClarityCheck(is_clear=True, refined_request=HiringRequest(**req))
    if schema is SearchPlan:
        return SearchPlan(title_variants=["Software Engineer"], where="Texas", country_code="us")
    if schema is BatchAnalysis:
        uids = re.findall(r"^\[(\d+)\]", last, re.M)
        return BatchAnalysis(postings=[PostingTags(uid=u, relevant=True, skills=["Postgres", "Python"]) for u in uids])
    if schema is BriefDraft:
        return BriefDraft(
            summary="Test summary.", suggested_title="Software Engineer", lead_skills=["python", "Nonexistent Skill"],
            insights=[InsightDraft(finding="demand finding", basis="demand"),
                      InsightDraft(finding="pay finding", basis="compensation")],
            outlook="Competitive", outlook_reason="Test reason.")
    raise AssertionError(f"unexpected schema {schema}")


def install(monkeypatch, relevant_by_level):
    """relevant_by_level: function(broaden_level) -> number of relevant postings the 'API' returns."""
    def fake_fetch(state):
        n = relevant_by_level(state.get("broaden_level", 0))
        return {"postings": make_postings(n), "relevant_count": n, "fetched_raw": n,
                "api_reported_total": 1234, "fetch_log": ["fake fetch"], "errors": []}
    monkeypatch.setattr(nodes, "structured_invoke", fake_structured)
    monkeypatch.setattr(nodes, "fetch_postings", fake_fetch)
    return build_graph()


def start(graph, role="Software Engineer", **extra):
    return run_until_pause_or_end(graph, {"request": {"role": role, "location": "Texas"}, **extra}, CFG)


def test_clear_request_skips_the_pause(monkeypatch):
    out = start(install(monkeypatch, lambda lvl: 20))
    assert out.status == "done"
    assert "ask_user" not in out.steps
    assert out.state["brief"]["hiring_outlook"]["rating"] == "Competitive"


def test_ambiguous_request_pauses_then_resumes_on_same_thread(monkeypatch):
    graph = install(monkeypatch, lambda lvl: 20)
    out = start(graph, role="Engineer")
    assert out.status == "paused"
    assert out.interrupt["type"] == "clarification"
    assert len(out.interrupt["questions"]) == 2

    out = run_until_pause_or_end(graph, Command(resume=["Software engineer", "Whole state"]), CFG)
    assert out.status == "done"
    qa = out.state["brief"]["run_notes"]["questions_and_answers"]
    assert [q["answer"] for q in qa] == ["Software engineer", "Whole state"]
    assert out.state["request"]["role"] == "Software Engineer"


def test_brief_numbers_come_from_postings(monkeypatch):
    out = start(install(monkeypatch, lambda lvl: 20))
    b = out.state["brief"]
    m = b["metrics"]
    assert m["postings_analysed"] == 20
    skills = {s["name"]: s["count"] for s in m["top_skills"]}
    assert skills == {"PostgreSQL": 20, "Python": 20}  # "Postgres" merged into PostgreSQL
    demand = b["insights"][0]
    assert demand["evidence_count"] == 20 and demand["confidence"] == "Medium"  # 10-29 postings
    assert b["recommendations"]["lead_skills"][0] == "Python"
    assert "Nonexistent Skill" not in b["recommendations"]["lead_skills"]  # LLM can't invent skills
    assert b["recommendations"]["salary_band"]["based_on_postings"] == 20


def test_broadens_at_most_twice_then_continues_with_what_it_has(monkeypatch):
    out = start(install(monkeypatch, lambda lvl: 4))  # never reaches the minimum
    assert out.status == "done"
    assert out.steps.count("fetch_postings") == 3  # initial + 2 retries, no more
    assert out.steps.count("broaden_search") == 2
    notes = out.state["brief"]["run_notes"]
    assert notes["search_retries_used"] == 2
    assert any("directional" in w for w in notes["warnings"])
    assert all(i["confidence"] != "High" for i in out.state["brief"]["insights"])


def test_stops_broadening_as_soon_as_enough(monkeypatch):
    out = start(install(monkeypatch, lambda lvl: 4 if lvl == 0 else 25))
    assert out.steps.count("broaden_search") == 1


def test_zero_postings_gives_honest_empty_brief(monkeypatch):
    out = start(install(monkeypatch, lambda lvl: 0))
    assert out.status == "done"
    assert out.state["brief"]["hiring_outlook"]["rating"] == "Insufficient data"
    assert out.state["brief"]["insights"] == []


def test_optional_plan_approval_pause(monkeypatch):
    graph = install(monkeypatch, lambda lvl: 20)
    out = start(graph, require_plan_approval=True)
    assert out.status == "paused" and out.interrupt["type"] == "plan_approval"
    out = run_until_pause_or_end(graph, Command(resume="ok"), CFG)
    assert out.status == "done"
