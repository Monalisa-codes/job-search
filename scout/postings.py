"""Posting hygiene: deduplication, title relevance, recency."""
import re
from datetime import datetime, timezone

_STOP = {"and", "or", "the", "of", "for", "in", "at", "a", "an", "to", "with", "-", "&"}
# Words that describe level, not the occupation; ignored when matching titles.
_LEVEL = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "intern", "trainee", "i", "ii", "iii"}


def norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9+# ]", " ", (text or "").lower())).strip()


def dedupe(postings: list[dict]) -> tuple[list[dict], int]:
    """Remove repeats by API id, then by (title, company, location). Keeps first seen."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple] = set()
    out: list[dict] = []
    for p in postings:
        pid = p.get("id")
        key = (norm(p.get("title")), norm(p.get("company")), norm(p.get("location")))
        if (pid and pid in seen_ids) or key in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(key)
        out.append(p)
    return out, len(postings) - len(out)


def _tokens(title: str, drop_level: bool = True) -> set[str]:
    toks = {t.rstrip("s") if len(t) > 3 else t for t in norm(title).split() if t not in _STOP}
    if drop_level:
        toks = {t for t in toks if t not in _LEVEL}
    return toks


def is_relevant(posting: dict, title_variants: list[str]) -> bool:
    """Cheap, deterministic title check (the LLM does a second, semantic check later).

    A posting matches a variant if (almost) all of the variant's core words appear in the
    posting title: 100% for 1-2 word variants, >=67% for longer ones.
    """
    ptoks = _tokens(posting.get("title", ""), drop_level=False)
    for variant in title_variants:
        vtoks = _tokens(variant)
        if not vtoks:
            continue
        need = 1.0 if len(vtoks) <= 2 else 0.67
        if len(vtoks & ptoks) / len(vtoks) >= need:
            return True
    return False


def age_days(posting: dict, now: datetime | None = None) -> float | None:
    created = posting.get("created")
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max((now - dt).total_seconds() / 86400, 0.0)
