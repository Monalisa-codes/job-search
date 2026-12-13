
import time
from functools import lru_cache
from typing import Type, TypeVar

from langchain.chat_models import init_chat_model
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from . import config as cfg

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when every attempt (primary + fallback) failed."""


def _create_model(provider: str, model: str):
    provider = provider.lower()

    if provider == "groq":
        return ChatGroq(
            model=model,
            temperature=0,
        )

    if provider in ("google", "gemini"):
        provider = "google_genai"

    return init_chat_model(
        model,
        model_provider=provider,
        temperature=0,
    )


@lru_cache(maxsize=4)
def get_llm(kind: str = "primary"):
    if kind == "fallback":
        if not (cfg.FALLBACK_LLM_PROVIDER and cfg.FALLBACK_LLM_MODEL):
            raise LLMError("No fallback model configured")

        return _create_model(
            cfg.FALLBACK_LLM_PROVIDER,
            cfg.FALLBACK_LLM_MODEL,
        )

    return _create_model(
        cfg.LLM_PROVIDER,
        cfg.LLM_MODEL,
    )


def _models() -> list:
    models = [get_llm("primary")]

    if cfg.FALLBACK_LLM_PROVIDER and cfg.FALLBACK_LLM_MODEL:
        models.append(get_llm("fallback"))

    return models


def structured_invoke(schema: Type[T], messages: list[BaseMessage]) -> T:
    """Call the LLM and return a validated Pydantic instance."""

    last_err: Exception | None = None

    for model in _models():
        runnable = model.with_structured_output(schema)
        msgs = list(messages)

        for attempt in range(cfg.LLM_RETRIES + 1):
            try:
                out = runnable.invoke(msgs)

                if out is None:
                    raise ValueError("model returned no structured output")

                if isinstance(out, dict):
                    out = schema.model_validate(out)

                return out

            except Exception as e:
                last_err = e

                msgs = list(messages) + [
                    HumanMessage(
                        f"Your previous reply was invalid "
                        f"({type(e).__name__}: {str(e)[:300]}). "
                        "Reply again, strictly following the required schema."
                    )
                ]

                if attempt < cfg.LLM_RETRIES:
                    time.sleep(min(2**attempt, 8))

    raise LLMError(f"LLM failed after retries: {last_err}")
