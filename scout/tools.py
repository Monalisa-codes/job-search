"""The jobs API exposed as a LangChain tool.

`search_jobs` uses response_format="content_and_artifact":
  * content  -> a SMALL JSON summary the model reads (counts, sample titles, errors)
  * artifact -> the full list of normalised postings, kept out of the LLM context

This keeps the model in charge of *how* to search (which title, which page, how far
back) without ever pasting hundreds of job descriptions into its context window.
"""
import html
import json
import re
import time

import requests
from langchain_core.tools import tool

from . import config as cfg

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}
_TAG_RE = re.compile(r"<[^>]+>")


def _clean(text: str | None) -> str:
    return html.unescape(_TAG_RE.sub("", text or "")).strip()


def _normalise(r: dict, country: str) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": _clean(r.get("title")),
        "company": _clean((r.get("company") or {}).get("display_name")) or "Unknown",
        "location": (r.get("location") or {}).get("display_name", ""),
        "description": _clean(r.get("description"))[:700],
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        # Adzuna fills salary with its own ML estimate when the employer gave none.
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "created": r.get("created"),
        "url": r.get("redirect_url"),
        "contract_time": r.get("contract_time"),
        "category": (r.get("category") or {}).get("label"),
        "country": country,
    }


def _get_with_retry(url: str, params: dict, attempts: int = 4) -> tuple[dict | None, str | None, bool]:
    """GET with exponential backoff. Returns (json, error, fatal)."""
    last = "unknown error"
    for i in range(attempts):
        try:
            resp = requests.get(url, params=params, timeout=15)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = f"network error: {type(e).__name__}"
            time.sleep(2**i)
            continue
        if resp.status_code == 200:
            try:
                return resp.json(), None, False
            except ValueError:
                last = "API returned invalid JSON"
                time.sleep(2**i)
                continue
        if resp.status_code in (401, 403):
            return None, "Jobs API rejected the credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY)", True
        if resp.status_code == 429:
            wait = min(int(resp.headers.get("Retry-After", 2**(i + 1)) or 2), 20)
            last = "rate limited (HTTP 429)"
            time.sleep(wait)
            continue
        if resp.status_code >= 500:
            last = f"server error (HTTP {resp.status_code})"
            time.sleep(2**i)
            continue
        return None, f"HTTP {resp.status_code}: {resp.text[:150]}", False  # other 4xx: don't retry
    return None, f"gave up after {attempts} attempts: {last}", False


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int = 30,
    title_only: bool = True,
) -> tuple[str, list[dict]]:
    """Search real, current job postings from the Adzuna API.

    Args:
        what: Job title or keywords, e.g. "Data Analyst".
        where: City, state or region, e.g. "Bangalore" or "Texas". Empty string = whole country.
        country: Two-letter country code: at, au, be, br, ca, ch, de, es, fr, gb, in, it, mx, nl, nz, pl, sg, us, za.
        page: Result page, starting at 1. Each page holds up to results_per_page postings.
        results_per_page: 1-50.
        max_days_old: Only postings published in the last N days.
        title_only: If true, keywords must appear in the job title (more precise, fewer results).

    Returns a short summary; the full postings are collected separately by the agent.
    """
    country = (country or "").lower().strip()
    app_id, app_key = cfg.adzuna_keys()
    summary: dict = {"query": what, "where": where, "country": country, "page": page}

    if not app_id or not app_key:
        summary.update(error="ADZUNA_APP_ID / ADZUNA_APP_KEY are not set", fatal=True)
        return json.dumps(summary), []
    if country not in ADZUNA_COUNTRIES:
        summary.update(error=f"Unsupported country '{country}'. Supported: {sorted(ADZUNA_COUNTRIES)}")
        return json.dumps(summary), []

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": max(1, min(int(results_per_page), 50)),
        "max_days_old": max(1, min(int(max_days_old), 365)),
        "sort_by": "date",
        "content-type": "application/json",
    }
    params["title_only" if title_only else "what"] = what
    if where:
        params["where"] = where

    url = f"{ADZUNA_BASE}/{country}/search/{max(1, min(int(page), 20))}"
    data, err, fatal = _get_with_retry(url, params)
    if err:
        summary.update(error=err, fatal=fatal)
        return json.dumps(summary), []

    postings = [_normalise(r, country) for r in data.get("results", [])]
    summary.update(
        returned=len(postings),
        total_matching_in_market=data.get("count"),
        sample_titles=[p["title"] for p in postings[:5]],
        note="Page is full; more pages may exist." if len(postings) == params["results_per_page"] else "Last page reached.",
    )
    return json.dumps(summary), postings
