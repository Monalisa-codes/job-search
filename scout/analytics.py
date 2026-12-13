"""Deterministic analytics: salary normalisation, skill merging, metrics, confidence.

Design rule: the LLM reads text (skills, relevance, wording); Python does the arithmetic.
That is how every number in the brief traces back to specific postings.
"""
import math
import re
import statistics
from collections import Counter, defaultdict

import requests

from . import config as cfg
from .models import CountItem, MarketMetrics, SalaryStats
from .postings import age_days, norm

# ----------------------------------------------------------------------------
# Salary
# ----------------------------------------------------------------------------

CURRENCY_BY_COUNTRY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "nz": "NZD",
    "sg": "SGD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "de": "EUR", "fr": "EUR", "it": "EUR", "nl": "EUR", "at": "EUR", "be": "EUR", "es": "EUR",
}
# (hourly_below, monthly_below): a "salary" under the first is treated as hourly,
# under the second as monthly, otherwise annual. Heuristic, documented in the README.
_THRESHOLDS = {
    "INR": (1_000, 100_000), "USD": (200, 8_000), "GBP": (150, 6_000), "EUR": (150, 6_000),
    "AUD": (200, 8_000), "CAD": (200, 8_000), "NZD": (200, 8_000), "SGD": (200, 6_000),
    "CHF": (200, 8_000), "ZAR": (1_000, 60_000), "PLN": (500, 30_000), "BRL": (500, 20_000),
    "MXN": (1_000, 60_000),
}
HOURS_PER_YEAR = 2080


def to_annual(value: float, currency: str) -> tuple[float, str | None]:
    """Return (annual_value, conversion) where conversion is 'hourly', 'monthly' or None."""
    hourly_below, monthly_below = _THRESHOLDS.get(currency, (200, 8_000))
    if value < hourly_below:
        return value * HOURS_PER_YEAR, "hourly"
    if value < monthly_below:
        return value * 12, "monthly"
    return value, None


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..1) of an already sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def round_sig(x: float, sig: int = 3) -> float:
    if x == 0:
        return 0.0
    return float(round(x, -int(math.floor(math.log10(abs(x)))) + (sig - 1)))


def fx_rate(src: str, dst: str) -> tuple[float | None, str | None]:
    """ECB rate via frankfurter.dev. Returns (rate, note). rate=None if unavailable."""
    if src == dst:
        return 1.0, None
    try:
        r = requests.get(
            "https://api.frankfurter.dev/v1/latest", params={"base": src, "symbols": dst}, timeout=8
        )
        r.raise_for_status()
        rate = r.json()["rates"][dst]
        return float(rate), f"Converted {src}->{dst} at {rate} (ECB reference rate, frankfurter.dev)."
    except Exception:
        return None, f"Could not fetch {src}->{dst} exchange rate; pay is shown in {src}."


def compute_salary_stats(
    postings: list[dict], local_currency: str, rate: float = 1.0, target_currency: str | None = None, note: str | None = None
) -> SalaryStats:
    """Median / middle-50% pay over postings that state pay, in ONE currency and period (annual)."""
    currency = target_currency or local_currency
    annuals: list[float] = []
    n_norm = n_estimated = 0
    for p in postings:
        if p.get("salary_predicted"):
            n_estimated += 1  # API estimate, not what the employer disclosed
            continue
        nums = [float(x) for x in (p.get("salary_min"), p.get("salary_max")) if x not in (None, "", 0)]
        nums = [n for n in nums if n > 0]
        if not nums:
            continue
        annual, conv = to_annual(sum(nums) / len(nums), local_currency)
        if conv:
            n_norm += 1
        annuals.append(annual)

    n_outliers = 0
    if len(annuals) >= 5:  # trim obvious data-entry errors (e.g. 10x off the median)
        med = statistics.median(annuals)
        kept = [a for a in annuals if med / 8 <= a <= med * 8]
        n_outliers, annuals = len(annuals) - len(kept), kept

    base = SalaryStats(
        currency=currency, n_disclosed=len(annuals),
        share_disclosed=round(len(annuals) / len(postings), 3) if postings else 0.0,
        n_normalised=n_norm, n_outliers_excluded=n_outliers, n_estimated_excluded=n_estimated, note=note,
    )
    if not annuals:
        return base
    vals = sorted(a * rate for a in annuals)
    base.median = round_sig(statistics.median(vals))
    base.p25 = round_sig(percentile(vals, 0.25))
    base.p75 = round_sig(percentile(vals, 0.75))
    base.minimum, base.maximum = round_sig(vals[0]), round_sig(vals[-1])
    return base


# ----------------------------------------------------------------------------
# Skills: merge spelling variants, count once per posting
# ----------------------------------------------------------------------------

SKILL_ALIASES: dict[str, list[str]] = {
    "PostgreSQL": ["postgres", "postgresql", "psql", "postgre sql"],
    "MySQL": ["mysql", "my sql"],
    "SQL": ["sql", "t-sql", "tsql", "pl/sql", "plsql", "structured query language"],
    "JavaScript": ["js", "javascript", "java script", "ecmascript", "es6"],
    "TypeScript": ["ts", "typescript"],
    "Node.js": ["node", "nodejs", "node js", "node.js"],
    "React": ["react", "reactjs", "react.js", "react js"],
    "Angular": ["angular", "angularjs", "angular.js"],
    "Vue.js": ["vue", "vuejs", "vue.js"],
    "Python": ["python", "python3", "python 3"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp", "c sharp"],
    ".NET": [".net", "dotnet", "dot net", ".net core", "asp.net"],
    "Go": ["go", "golang"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Google Cloud": ["gcp", "google cloud", "google cloud platform"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Docker": ["docker", "containers", "containerization"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration", "continuous delivery"],
    "Git": ["git", "github", "version control"],
    "Power BI": ["power bi", "powerbi", "microsoft power bi"],
    "Tableau": ["tableau"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["tensorflow", "tensor flow"],
    "PyTorch": ["pytorch", "py torch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "R": ["r", "r programming"],
    "Apache Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop", "apache hadoop"],
    "Apache Kafka": ["kafka", "apache kafka"],
    "Snowflake": ["snowflake"],
    "ETL": ["etl", "elt", "etl/elt"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboards", "dashboarding"],
    "Statistics": ["statistics", "statistical analysis", "statistical modelling", "statistical modeling"],
    "REST APIs": ["rest", "rest api", "rest apis", "restful", "restful apis", "restful api"],
    "Microservices": ["microservices", "micro services"],
    "MongoDB": ["mongodb", "mongo", "mongo db"],
    "Redis": ["redis"],
    "Linux": ["linux", "unix"],
    "Agile": ["agile", "scrum", "agile/scrum"],
    "Salesforce": ["salesforce", "sfdc"],
    "SAP": ["sap"],
    "Looker": ["looker", "looker studio", "data studio"],
    "Terraform": ["terraform"],
    "Jira": ["jira"],
}
_KEY_RE = re.compile(r"[^a-z0-9+#.]")


def _skey(s: str) -> str:
    return _KEY_RE.sub("", s.lower())


_LOOKUP: dict[str, str] = {}
for _canon, _aliases in SKILL_ALIASES.items():
    _LOOKUP[_skey(_canon)] = _canon
    for _a in _aliases:
        _LOOKUP[_skey(_a)] = _canon

# Soft/generic phrases that are not useful "skills to lead the ad with".
_GENERIC = {"communication", "teamwork", "leadership", "problemsolving", "attentiontodetail", "english",
            "timemanagement", "collaboration", "motivated", "selfmotivated", "interpersonalskills"}


def canonical_skill(raw: str) -> tuple[str, str] | None:
    """Map a raw skill string to (merge_key, display_name); None if empty/generic."""
    raw = (raw or "").strip().strip(".,;:()[]")
    if len(raw) < 1 or len(raw) > 60:
        return None
    key = _skey(raw)
    if not key or key in _GENERIC:
        return None
    if key in _LOOKUP:
        canon = _LOOKUP[key]
        return _skey(canon), canon
    return key, (raw.title() if raw.islower() else raw)


def count_skills(skills_by_posting: dict[str, list[str]]) -> list[CountItem]:
    """Count each skill ONCE per posting, merging spelling variants. Share = of postings covered."""
    denom = len(skills_by_posting)
    counts: Counter = Counter()
    display: dict[str, Counter] = defaultdict(Counter)
    for skills in skills_by_posting.values():
        keys_here: set[str] = set()
        for raw in skills:
            c = canonical_skill(raw)
            if not c:
                continue
            key, disp = c
            display[key][disp] += 1
            keys_here.add(key)
        counts.update(keys_here)  # a set => once per posting
    items = [
        CountItem(name=display[k].most_common(1)[0][0], count=n, share=round(n / denom, 3) if denom else 0.0)
        for k, n in counts.most_common()
    ]
    return items


# ----------------------------------------------------------------------------
# Employers, recency, and the metrics bundle
# ----------------------------------------------------------------------------

_SUFFIX = re.compile(r"\b(inc|ltd|llc|pvt|private|limited|corp|corporation|co|plc|gmbh|lp|llp)\b\.?")


def top_employers(postings: list[dict], n: int = 10) -> tuple[list[CountItem], int]:
    names: Counter = Counter()
    display: dict[str, str] = {}
    for p in postings:
        company = (p.get("company") or "").strip()
        if not company or company.lower() == "unknown":
            continue
        key = norm(_SUFFIX.sub("", company.lower())) or norm(company)
        names[key] += 1
        display.setdefault(key, company)
    total = sum(names.values())
    items = [CountItem(name=display[k], count=c, share=round(c / total, 3)) for k, c in names.most_common(n)]
    return items, len(names)


def compute_metrics(
    *, fetched: int, unique: int, keyword_relevant: int, final: list[dict], skills_by_posting: dict[str, list[str]],
    api_total: int | None, salary: SalaryStats,
) -> MarketMetrics:
    ages = [a for a in (age_days(p) for p in final) if a is not None]
    employers, distinct = top_employers(final)
    return MarketMetrics(
        postings_fetched=fetched,
        postings_unique=unique,
        postings_relevant=keyword_relevant,
        postings_analysed=len(final),
        skills_covered=len(skills_by_posting),
        api_reported_total=api_total,
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        share_last_7_days=round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else 0.0,
        share_last_30_days=round(sum(a <= 30 for a in ages) / len(ages), 3) if ages else 0.0,
        distinct_employers=distinct,
        top_employers=employers,
        top_skills=count_skills(skills_by_posting)[:20],
        salary=salary,
    )


# ----------------------------------------------------------------------------
# Confidence tags
# ----------------------------------------------------------------------------


def confidence_for(n: int, thin_run: bool = False, dispersion: float | None = None) -> str:
    """High >= 30 postings, Medium 10-29, Low < 10; capped at Medium when the whole run was thin
    or the evidence is mixed (wide pay spread). Rationale in the README."""
    level = 2 if n >= cfg.HIGH_MIN_POSTINGS else 1 if n >= cfg.MEDIUM_MIN_POSTINGS else 0
    if thin_run:
        level = min(level, 1)
    if dispersion is not None and dispersion > cfg.HIGH_DISPERSION_LIMIT:
        level = min(level, 1)
    return ["Low", "Medium", "High"][level]
