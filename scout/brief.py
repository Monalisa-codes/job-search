"""Turns metrics + an LLM draft into the final, validated MarketBrief (JSON + Markdown).

The LLM supplies wording and judgement (summary, insight text, title, outlook).
Python supplies every number, evidence count and confidence tag.
"""
from datetime import datetime, timezone

from . import config as cfg
from .analytics import confidence_for
from .models import (
    QA, BriefDraft, HiringOutlook, Insight, MarketBrief, MarketMetrics, Recommendations,
    RunNotes, SalaryBand, SourcePosting,
)


def _evidence(basis: str, skill: str | None, m: MarketMetrics) -> int:
    """Number of postings that actually back an insight, derived from metrics (not from the LLM)."""
    if basis == "compensation":
        return m.salary.n_disclosed
    if basis == "skills":
        if skill:
            for s in m.top_skills:
                if s.name.lower() == skill.lower():
                    return s.count
            return 0
        return m.skills_covered
    return m.postings_analysed


def _dispersion(m: MarketMetrics) -> float | None:
    s = m.salary
    if s.median and s.p25 is not None and s.p75 is not None and s.median > 0:
        return (s.p75 - s.p25) / s.median
    return None


def _run_notes(state: dict, m: MarketMetrics, warnings: list[str]) -> RunNotes:
    return RunNotes(
        questions_and_answers=[QA(**q) for q in state.get("qa_log", [])],
        postings_fetched=m.postings_fetched,
        postings_after_dedupe=m.postings_unique,
        postings_relevant=m.postings_relevant,
        postings_analysed=m.postings_analysed,
        search_retries_used=state.get("broaden_level", 0),
        assumptions=list(dict.fromkeys(state.get("assumptions", []))),
        warnings=list(dict.fromkeys(warnings)),
    )


def build_brief(state: dict, m: MarketMetrics, draft: BriefDraft, final_postings: list[dict], warnings: list[str]) -> MarketBrief:
    req = state["request"]
    thin = m.postings_analysed < cfg.MIN_RELEVANT_POSTINGS
    disp = _dispersion(m)

    insights = []
    for d in draft.insights[:6]:
        n = _evidence(d.basis, d.skill, m)
        insights.append(
            Insight(
                finding=d.finding, basis=d.basis, evidence_count=n,
                confidence=confidence_for(n, thin_run=thin, dispersion=disp if d.basis == "compensation" else None),
            )
        )

    # Lead skills must come from the measured skill list.
    allowed = {s.name.lower(): s.name for s in m.top_skills[:15]}
    lead = [allowed[x.lower()] for x in draft.lead_skills if x.lower() in allowed]
    lead = list(dict.fromkeys(lead))
    for s in m.top_skills:  # top up to at least 3 if the model picked few valid ones
        if len(lead) >= 3:
            break
        if s.name not in lead:
            lead.append(s.name)

    sal = m.salary
    if sal.n_disclosed >= cfg.MIN_SALARY_POSTINGS_FOR_BAND and sal.median:
        band = SalaryBand(low=sal.p25, median=sal.median, high=sal.p75, currency=sal.currency, based_on_postings=sal.n_disclosed)
        sal_note = f"Middle 50% of {sal.n_disclosed} postings that state pay ({sal.share_disclosed:.0%} of analysed postings)."
    else:
        band = None
        sal_note = (
            f"Only {sal.n_disclosed} posting(s) state pay - too few for a reliable band. "
            "Benchmark against another source before quoting a number."
        )

    sources = [
        SourcePosting(title=p["title"], company=p["company"], location=p["location"], url=p.get("url"))
        for p in final_postings[:10]
    ]
    return MarketBrief(
        role=req["role"], location=req["location"], generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=draft.summary, insights=insights,
        recommendations=Recommendations(suggested_title=draft.suggested_title, salary_band=band, salary_note=sal_note, lead_skills=lead[:8]),
        hiring_outlook=HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason),
        metrics=m, run_notes=_run_notes(state, m, warnings), sources=sources,
    )


def build_empty_brief(state: dict, m: MarketMetrics, reason: str, warnings: list[str]) -> MarketBrief:
    """Honest brief for runs with nothing to analyse (no postings, unsupported country, API down...)."""
    req = state.get("request", {})
    return MarketBrief(
        role=req.get("role", ""), location=req.get("location", ""),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=f"No market brief could be produced: {reason}",
        insights=[],
        recommendations=Recommendations(suggested_title=req.get("role", ""), salary_note="No salary evidence available."),
        hiring_outlook=HiringOutlook(rating="Insufficient data", reason=reason),
        metrics=m, run_notes=_run_notes(state, m, warnings + [reason]), sources=[],
    )


def _money(x: float | None, cur: str) -> str:
    return "n/a" if x is None else f"{cur} {x:,.0f}"


def render_markdown(b: MarketBrief) -> str:
    m, n = b.metrics, b.run_notes
    L: list[str] = [f"# Talent Market Brief: {b.role}, {b.location}", f"*Generated {b.generated_at} from live job postings.*", ""]
    L += ["## Summary", b.summary, ""]

    L += [f"## Hiring outlook: **{b.hiring_outlook.rating}**", b.hiring_outlook.reason, ""]

    L.append("## Insights")
    if b.insights:
        for i in b.insights:
            L.append(f"- **[{i.confidence}]** {i.finding} *(based on {i.evidence_count} postings)*")
    else:
        L.append("_No insights: not enough data._")
    L.append("")

    r = b.recommendations
    L += ["## Recommendations", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        s = r.salary_band
        L.append(f"- **Salary band ({s.currency}/{s.period}):** {_money(s.low, s.currency)} - {_money(s.high, s.currency)} (median {_money(s.median, s.currency)})")
    if r.salary_note:
        L.append(f"  - {r.salary_note}")
    if r.lead_skills:
        L.append(f"- **Lead the job description with:** {', '.join(r.lead_skills)}")
    L.append("")

    L += ["## Key numbers", "| Metric | Value |", "|---|---|",
          f"| Postings analysed | {m.postings_analysed} |",
          f"| Distinct employers | {m.distinct_employers} |",
          f"| Median posting age | {m.median_age_days if m.median_age_days is not None else 'n/a'} days |",
          f"| Posted in last 7 / 30 days | {m.share_last_7_days:.0%} / {m.share_last_30_days:.0%} |",
          f"| Postings disclosing pay | {m.salary.n_disclosed} ({m.salary.share_disclosed:.0%}) |"]
    if m.api_reported_total is not None:
        L.append(f"| Total matching ads reported by the jobs API | {m.api_reported_total:,} |")
    L.append("")
    if m.top_employers:
        L += ["**Top hiring employers:** " + ", ".join(f"{e.name} ({e.count})" for e in m.top_employers[:8]), ""]
    if m.top_skills:
        L += ["**Most-requested skills** (once per posting; share of postings with skill extraction): "
              + ", ".join(f"{s.name} ({s.count}, {s.share:.0%})" for s in m.top_skills[:12]), ""]

    L.append("## Run notes")
    if n.questions_and_answers:
        L.append("**Clarifying questions and answers:**")
        L += [f"- Q: {q.question}  \n  A: {q.answer}" for q in n.questions_and_answers]
    else:
        L.append("- No clarifying questions were needed.")
    L += [f"- Postings: {n.postings_fetched} fetched -> {n.postings_after_dedupe} after de-duplication -> "
          f"{n.postings_relevant} title-relevant -> {n.postings_analysed} analysed.",
          f"- Search broadened {n.search_retries_used} time(s) (max 2)."]
    if m.salary.note:
        L.append(f"- Currency: {m.salary.note}")
    if m.salary.n_normalised:
        L.append(f"- {m.salary.n_normalised} posting(s) quoted hourly/monthly pay and were converted to annual.")
    if m.salary.n_estimated_excluded:
        L.append(f"- {m.salary.n_estimated_excluded} posting(s) carried API-estimated salaries; excluded (only employer-stated pay is used).")
    if m.salary.n_outliers_excluded:
        L.append(f"- {m.salary.n_outliers_excluded} implausible salary value(s) excluded as outliers.")
    for a in n.assumptions:
        L.append(f"- Assumption: {a}")
    for w in n.warnings:
        L.append(f"- Warning: {w}")
    L.append("")

    if b.sources:
        L.append("## Sample postings behind these numbers")
        for s in b.sources:
            link = f" - {s.url}" if s.url else ""
            L.append(f"- {s.title}, {s.company} ({s.location}){link}")
        L.append("")
    L += ["---", "*Confidence: High >= 30 postings, Medium 10-29, Low < 10; capped at Medium for thin runs or wide pay spreads.*"]
    return "\n".join(L)
