"""Pydantic schemas: LLM structured outputs, computed metrics, and the final brief.

State inside the graph is kept as plain dicts (model_dump) so the checkpointer
serialises it trivially; these models are used at the edges (LLM output,
validation, final brief).
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

# ----------------------------------------------------------------------------
# Request / clarification / plan
# ----------------------------------------------------------------------------


class HiringRequest(BaseModel):
    role: str = ""
    location: str = ""
    seniority: Optional[str] = Field(None, description="e.g. junior, mid, senior, lead")
    work_mode: Optional[str] = Field(None, description="remote, on-site or hybrid")
    currency: Optional[str] = Field(None, description="ISO code the user wants pay in, e.g. USD")
    details: Optional[str] = Field(None, description="any other free-text context")


class ClarityCheck(BaseModel):
    """LLM verdict on whether the request is specific enough to search."""

    is_clear: bool = Field(description="True if postings can be searched without more input")
    questions: list[str] = Field(
        default_factory=list, description="1-3 short clarifying questions if not clear"
    )
    refined_request: HiringRequest = Field(
        description="Best current version of the request, folding in any answers given so far"
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Assumptions made when interpreting the request/answers"
    )
    reasoning: str = ""


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, description="2-5 job title variants to search")
    where: str = Field(description="Place string for the jobs API (city/state/region). Empty = whole country")
    country_code: str = Field(description="Two-letter country code supported by the jobs API, e.g. us, gb, in")
    max_days_old: int = Field(30, description="Only postings newer than this many days")
    target_postings: int = Field(150, description="How many postings to aim for")
    title_only: bool = Field(True, description="Match keywords in the title only (more precise)")
    rationale: str = ""


# ----------------------------------------------------------------------------
# Batch analysis (LLM output)
# ----------------------------------------------------------------------------


class PostingTags(BaseModel):
    uid: str = Field(description="The posting id exactly as given in the input, e.g. '17'")
    relevant: bool = Field(description="Is this really a posting for the requested role?")
    skills: list[str] = Field(
        default_factory=list,
        description="Hard skills, tools, technologies, certifications named in the posting (max 12)",
    )


class BatchAnalysis(BaseModel):
    postings: list[PostingTags]


# ----------------------------------------------------------------------------
# Deterministic metrics (computed in Python, never by the LLM)
# ----------------------------------------------------------------------------


class CountItem(BaseModel):
    name: str
    count: int
    share: float = Field(description="count / denominator, 0..1")


class SalaryStats(BaseModel):
    currency: str
    period: str = "year"
    n_disclosed: int = 0
    share_disclosed: float = 0.0
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    n_normalised: int = Field(0, description="postings whose hourly/monthly pay was converted to annual")
    n_outliers_excluded: int = 0
    n_estimated_excluded: int = Field(0, description="API-estimated (not employer-stated) salaries ignored")
    note: Optional[str] = None


class MarketMetrics(BaseModel):
    postings_fetched: int = 0
    postings_unique: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    skills_covered: int = Field(0, description="postings with LLM skill extraction (skill-share denominator)")
    api_reported_total: Optional[int] = Field(None, description="largest 'total matching ads' count the API reported")
    median_age_days: Optional[float] = None
    share_last_7_days: float = 0.0
    share_last_30_days: float = 0.0
    distinct_employers: int = 0
    top_employers: list[CountItem] = Field(default_factory=list)
    top_skills: list[CountItem] = Field(default_factory=list)
    salary: SalaryStats


# ----------------------------------------------------------------------------
# Brief: LLM draft, then the final assembled brief
# ----------------------------------------------------------------------------

Basis = Literal["demand", "compensation", "skills", "employers", "recency", "overall"]


class InsightDraft(BaseModel):
    finding: str = Field(description="One specific finding using ONLY numbers from the metrics")
    basis: Basis = Field(description="Which metric family the finding rests on")
    skill: Optional[str] = Field(None, description="If basis=skills and about one skill, its name")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(description="3-6 insights")
    suggested_title: str
    lead_skills: list[str] = Field(description="Up to 8 skills, taken from top_skills only")
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line, grounded in the metrics")


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    evidence_count: int = Field(description="Number of postings behind this insight")
    basis: str


class SalaryBand(BaseModel):
    low: float
    median: float
    high: float
    currency: str
    period: str = "year"
    based_on_postings: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    salary_note: Optional[str] = None
    lead_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    # "Insufficient data" is used only when there are no analysable postings at all.
    rating: Literal["Favourable", "Competitive", "Hard to fill", "Insufficient data"]
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_after_dedupe: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    search_retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SourcePosting(BaseModel):
    title: str
    company: str
    location: str
    url: Optional[str] = None


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    metrics: MarketMetrics
    run_notes: RunNotes
    sources: list[SourcePosting] = Field(default_factory=list, description="Sample of postings the numbers come from")
