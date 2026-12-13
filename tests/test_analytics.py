from scout.analytics import (
    canonical_skill, compute_salary_stats, confidence_for, count_skills, percentile, to_annual,
)
from scout.postings import dedupe, is_relevant


def test_skill_variants_merge_and_count_once_per_posting():
    items = count_skills({
        "1": ["Postgres", "PostgreSQL", "postgres", "Python"],  # same posting lists it 3 ways -> counts once
        "2": ["PostgreSQL", "python"],
        "3": ["Communication", "Teamwork", "SQL"],  # soft skills are dropped
    })
    by_name = {i.name: i for i in items}
    assert by_name["PostgreSQL"].count == 2
    assert by_name["Python"].count == 2
    assert "Communication" not in by_name
    assert by_name["PostgreSQL"].share == round(2 / 3, 3)


def test_canonical_skill_aliases():
    assert canonical_skill("JS")[1] == "JavaScript"
    assert canonical_skill("k8s")[1] == "Kubernetes"
    assert canonical_skill("Power-BI")[1] == "Power BI"
    assert canonical_skill("") is None


def test_to_annual_hourly_monthly_annual():
    assert to_annual(50, "USD") == (50 * 2080, "hourly")
    assert to_annual(5000, "USD") == (60000, "monthly")
    assert to_annual(90000, "USD") == (90000, None)
    assert to_annual(60000, "INR") == (720000, "monthly")


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([10], 0.25) == 10
    assert percentile([0, 100], 0.25) == 25


def _p(lo, hi, predicted=False):
    return {"salary_min": lo, "salary_max": hi, "salary_predicted": predicted}


def test_salary_stats_ignores_estimates_and_normalises_units():
    posts = [_p(80000, 100000), _p(90000, 110000), _p(100000, 120000), _p(60, 80),  # hourly -> annual
             _p(None, None), _p(500000, 600000, predicted=True)]
    s = compute_salary_stats(posts, "USD")
    assert s.n_disclosed == 4
    assert s.n_normalised == 1
    assert s.n_estimated_excluded == 1
    assert s.share_disclosed == round(4 / 6, 3)
    assert s.p25 <= s.median <= s.p75


def test_salary_outlier_trimmed():
    posts = [_p(90000, 100000)] * 6 + [_p(90_000_000, 90_000_000)]
    s = compute_salary_stats(posts, "USD")
    assert s.n_outliers_excluded == 1


def test_no_salary_data_is_handled():
    s = compute_salary_stats([_p(None, None)] * 3, "USD")
    assert s.n_disclosed == 0 and s.median is None


def test_dedupe_by_id_and_by_content():
    a = {"id": "1", "title": "Data Analyst", "company": "Acme Inc", "location": "Bangalore"}
    b = {"id": "2", "title": "Data  Analyst", "company": "acme inc", "location": "bangalore"}  # same content, new id
    c = {"id": "1", "title": "Other", "company": "X", "location": "Y"}  # same id
    d = {"id": "4", "title": "Data Analyst", "company": "Other Co", "location": "Bangalore"}
    out, removed = dedupe([a, b, c, d])
    assert [p["id"] for p in out] == ["1", "4"] and removed == 2


def test_relevance_matching():
    variants = ["Data Analyst"]
    assert is_relevant({"title": "Senior Data Analyst - Pricing"}, variants)
    assert is_relevant({"title": "Data Analysts"}, variants)
    assert not is_relevant({"title": "Data Engineer"}, variants)
    assert not is_relevant({"title": "Financial Analyst"}, variants)


def test_confidence_thresholds():
    assert confidence_for(45) == "High"
    assert confidence_for(15) == "Medium"
    assert confidence_for(3) == "Low"
    assert confidence_for(45, thin_run=True) == "Medium"  # thin run can never be High
    assert confidence_for(45, dispersion=1.2) == "Medium"  # mixed evidence is capped
