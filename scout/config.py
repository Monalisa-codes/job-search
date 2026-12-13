"""Central configuration. Everything tunable lives here or in .env."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# --- Routing thresholds -------------------------------------------------------
# Fewer relevant postings than this => "not enough", broaden the search.
MIN_RELEVANT_POSTINGS = _int("MIN_RELEVANT_POSTINGS", 15)
# The spec says: broaden at most twice, then continue with what we have.
MAX_SEARCH_RETRIES = 2
# How many times we may pause to ask clarifying questions before we proceed
# with explicit assumptions (guards against vague answers looping forever).
MAX_CLARIFY_ROUNDS = 2
# How many times the user may edit the search plan (optional second pause).
MAX_PLAN_EDIT_ROUNDS = 2

# --- Fetching -------------------------------------------------------------------
MAX_TOOL_ROUNDS = 6  # model <-> tool loop iterations per fetch
MAX_TOOL_CALLS_PER_FETCH = _int("MAX_TOOL_CALLS_PER_FETCH", 8)

# --- Analysis -------------------------------------------------------------------
BATCH_SIZE = _int("BATCH_SIZE", 40)  # postings per LLM batch
MAX_POSTINGS_ANALYSED = _int("MAX_POSTINGS_ANALYSED", 600)  # hard cap

# --- Confidence thresholds (justified in README) ---------------------------------
HIGH_MIN_POSTINGS = 30
MEDIUM_MIN_POSTINGS = 10
HIGH_DISPERSION_LIMIT = 0.8  # (p75-p25)/median above this => "mixed evidence"
MIN_SALARY_POSTINGS_FOR_BAND = 5

# --- LLM ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
FALLBACK_LLM_PROVIDER = os.getenv("FALLBACK_LLM_PROVIDER", "")
FALLBACK_LLM_MODEL = os.getenv("FALLBACK_LLM_MODEL", "")
LLM_RETRIES = 2  # extra attempts per model on malformed output


def adzuna_keys() -> tuple[str, str]:
    return os.getenv("ADZUNA_APP_ID", ""), os.getenv("ADZUNA_APP_KEY", "")
