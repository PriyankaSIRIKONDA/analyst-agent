"""Tracing with Langfuse (self-hosted or cloud), switched on only when its keys are set.

Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST (for a self-hosted server,
for example http://localhost:3000). Then:

* every graph run becomes a Langfuse trace with one span per node (LangGraph callback), and
* every model call is logged by LiteLLM with its tokens, cost and latency (``langfuse_otel``).

Personal data is masked in everything that is sent (pii.py): the prompts, the answers and the state
of each node. LiteLLM's own Langfuse logger is therefore told to leave the messages out, because
it would send them unmasked; tokens, cost and latency still arrive.

Without the keys nothing is imported or sent anywhere.
"""

from __future__ import annotations

import logging
import os

from analyst_agent.pii import mask_any

log = logging.getLogger("analyst_agent")


def langfuse_enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def setup_tracing() -> list:
    """Turn tracing on if configured. Returns the LangGraph callbacks to pass on each run."""
    if not langfuse_enabled():
        return []
    try:
        import litellm
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler
    except ImportError:  # the package is optional at run time
        log.warning("Langfuse keys are set but the langfuse package is not installed.")
        return []
    Langfuse(mask=lambda *, data, **_: mask_any(data))  # the client CallbackHandler() picks up
    litellm.turn_off_message_logging = True
    if "langfuse_otel" not in (litellm.callbacks or []):
        litellm.callbacks = [*(litellm.callbacks or []), "langfuse_otel"]
    return [CallbackHandler()]
