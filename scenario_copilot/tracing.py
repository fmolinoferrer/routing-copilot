"""Optional tracing: LangSmith, Langfuse, both, or neither, chosen by what's in .env.

  LangSmith  LANGSMITH_TRACING=true + LANGSMITH_API_KEY      (picked up by LangChain itself)
  Langfuse   LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY        (pip install langfuse; we attach
             [+ LANGFUSE_BASE_URL for EU / self-hosted]        its LangChain callback handler)

Either way, one conversation (thread_id) shows up as one session/thread, and every graph node
and model call inside it is traced. Nothing here changes how the copilot behaves.
"""

from __future__ import annotations

import os
from functools import lru_cache


def langsmith_on() -> bool:
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


def langfuse_on() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")) and _langfuse_handler() is not None


def backends() -> list[str]:
    """Which tracing services are active, for the UI badge and CLI banner."""
    return [name for name, on in (("LangSmith", langsmith_on()), ("Langfuse", langfuse_on())) if on]


@lru_cache(maxsize=1)
def _langfuse_handler():
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        print("Langfuse keys are set but the package isn't installed: pip install langfuse")
        return None
    return CallbackHandler()


def callbacks() -> list:
    """Callback handlers to attach to a LangChain/LangGraph call (LangSmith needs none)."""
    return [_langfuse_handler()] if langfuse_on() else []


def run_config(thread_id: str, run_name: str, tags: list[str]) -> dict:
    """LangGraph config for one run: checkpoint thread + labels both tracing services read."""
    config = {
        "configurable": {"thread_id": thread_id},
        "run_name": run_name,
        "tags": tags,
        "metadata": {"thread_id": thread_id},  # LangSmith groups a conversation on this
    }
    if langfuse_on():
        config["callbacks"] = callbacks()
        config["metadata"].update(langfuse_session_id=thread_id, langfuse_tags=tags)
    return config


def flush() -> None:
    """Send buffered Langfuse events before a short-lived process (CLI, evals) exits."""
    if langfuse_on():
        from langfuse import get_client

        get_client().flush()
