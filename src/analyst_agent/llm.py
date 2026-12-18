"""Thin wrapper over LiteLLM with tool calling, plus a scripted FakeLLM for tests.

Both classes have the same methods, ``complete(messages, tools) -> LLMResponse`` and its
async twin ``acomplete``, so the agent and the graph do not care which one they receive.
The LangGraph engine (graph.py) uses ``acomplete`` so that per-node timeouts can cancel a call.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field

DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"
RETRY_BACKOFF_S = (2, 4, 8, 16, 32)  # wait before retry 1..5
RETRYABLE_ERRORS = (
    "RateLimitError",
    "APIConnectionError",
    "Timeout",
    "InternalServerError",
    "ServiceUnavailableError",
)


def retryable_exceptions(litellm_module) -> tuple[type, ...]:
    """The litellm exception classes worth retrying. Names missing in this version are skipped."""
    found = [getattr(litellm_module, name, None) for name in RETRYABLE_ERRORS]
    return tuple(e for e in found if isinstance(e, type) and issubclass(e, BaseException))


@dataclass
class ToolCall:
    """One tool call requested by the model."""

    name: str
    arguments: dict
    id: str = "call_0"


@dataclass
class LLMResponse:
    """What the model said in one turn, plus usage numbers."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None  # None when LiteLLM cannot price the model

    def assistant_message(self) -> dict:
        """This turn as an OpenAI-style message, to append to the conversation history."""
        message: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in self.tool_calls
            ]
        return message


class LiteLLMClient:
    """Calls any model supported by LiteLLM. The model name comes from the MODEL env variable."""

    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.0,
        min_interval_s: float = 0.0,
        fallback_model: str | None = None,
        request_timeout_s: float | None = None,
        backoff_s: tuple[float, ...] = RETRY_BACKOFF_S,
        api_base: str | None = None,
    ):
        self.model = model or os.getenv("MODEL") or DEFAULT_MODEL  # empty MODEL -> default
        # A self-hosted OpenAI-compatible server for the main model, e.g. llama.cpp's
        # llama-server or vLLM at http://localhost:8080/v1 with MODEL=openai/<name>.
        # The fallback model keeps its provider's own endpoint.
        self.api_base = api_base or os.getenv("MODEL_API_BASE") or None
        self.temperature = temperature
        self.min_interval_s = min_interval_s  # minimum gap between two calls (rate limits)
        # Tried once when the main model still fails after its retries (e.g. a Groq model).
        self.fallback_model = fallback_model or None
        self.request_timeout_s = request_timeout_s  # passed to LiteLLM as `timeout`
        # Waits before each retry. The graph passes () because its nodes retry themselves.
        self.backoff_s = tuple(backoff_s)
        self._last_call = None

    def _wait_for_interval(self) -> None:
        """Sleep so that consecutive calls are at least min_interval_s apart."""
        if self.min_interval_s > 0 and self._last_call is not None:
            wait = self.min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
        self._last_call = time.monotonic()

    async def _await_interval(self) -> None:
        """Async version of _wait_for_interval (the time slot is reserved before sleeping)."""
        if self.min_interval_s > 0 and self._last_call is not None:
            wait = self.min_interval_s - (time.monotonic() - self._last_call)
            self._last_call = time.monotonic() + max(wait, 0)
            if wait > 0:
                await asyncio.sleep(wait)
            return
        self._last_call = time.monotonic()

    def _kwargs(self, model: str, messages, tools, tool_choice) -> dict:
        kwargs = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "temperature": self.temperature,
            "num_retries": 0,  # we retry here, so litellm must not retry as well
            # LiteLLM 1.106 imports its MCP proxy code (and the optional `mcp` package)
            # for every call with tools unless this private flag is set.
            "_skip_mcp_handler": True,
        }
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if self.request_timeout_s is not None:
            kwargs["timeout"] = self.request_timeout_s
        if self.api_base and model == self.model:
            kwargs["api_base"] = self.api_base
            # A local server ignores the key, but the OpenAI client refuses to start without one.
            kwargs["api_key"] = os.getenv("MODEL_API_KEY") or "local"
        return kwargs

    def _models(self) -> list[str]:
        return [self.model] + ([self.fallback_model] if self.fallback_model else [])

    def _completion_with_retries(
        self, litellm, messages: list[dict], tools: list[dict], tool_choice: dict | None = None
    ):
        """Call litellm.completion; retry transient errors with a growing wait, then fall back."""
        retryable = retryable_exceptions(litellm)
        models = self._models()
        for index, model in enumerate(models):
            for attempt in range(len(self.backoff_s) + 1):
                self._wait_for_interval()
                try:
                    return litellm.completion(**self._kwargs(model, messages, tools, tool_choice))
                except retryable:
                    if attempt < len(self.backoff_s):
                        time.sleep(self.backoff_s[attempt])
                    elif index == len(models) - 1:
                        raise
        raise AssertionError("unreachable")

    async def _acompletion_with_retries(
        self, litellm, messages: list[dict], tools: list[dict], tool_choice: dict | None = None
    ):
        """Async twin of _completion_with_retries."""
        retryable = retryable_exceptions(litellm)
        models = self._models()
        for index, model in enumerate(models):
            for attempt in range(len(self.backoff_s) + 1):
                await self._await_interval()
                try:
                    return await litellm.acompletion(
                        **self._kwargs(model, messages, tools, tool_choice)
                    )
                except retryable:
                    if attempt < len(self.backoff_s):
                        await asyncio.sleep(self.backoff_s[attempt])
                    elif index == len(models) - 1:
                        raise
        raise AssertionError("unreachable")

    @staticmethod
    def _to_response(litellm, response) -> LLMResponse:
        message = response.choices[0].message

        tool_calls = []
        for raw in message.tool_calls or []:
            try:
                arguments = json.loads(raw.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}  # the tool will answer "missing argument" and the model retries
            tool_calls.append(ToolCall(name=raw.function.name, arguments=arguments, id=raw.id))

        usage = getattr(response, "usage", None)
        try:
            cost = litellm.completion_cost(completion_response=response)
        except Exception:  # unknown model price: report no cost rather than fail
            cost = None

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cost_usd=cost,
        )

    def complete(
        self, messages: list[dict], tools: list[dict], tool_choice: dict | None = None
    ) -> LLMResponse:
        """One model turn. `tool_choice` (OpenAI format) can force a specific tool."""
        import litellm  # imported here so tests that use FakeLLM do not need it

        response = self._completion_with_retries(litellm, messages, tools, tool_choice)
        return self._to_response(litellm, response)

    async def acomplete(
        self, messages: list[dict], tools: list[dict], tool_choice: dict | None = None
    ) -> LLMResponse:
        """Async version of complete(), cancellable by the graph's per-node timeout."""
        import litellm

        response = await self._acompletion_with_retries(litellm, messages, tools, tool_choice)
        return self._to_response(litellm, response)


class FakeLLM:
    """Returns pre-written responses in order. Used by the tests and offline demos."""

    def __init__(self, script: list[LLMResponse | BaseException]):
        self.script = list(script)
        self.calls: list[list[dict]] = []  # the messages received at each turn
        self.tool_choices: list[dict | None] = []  # the tool_choice of each turn

    def complete(
        self, messages: list[dict], tools: list[dict], tool_choice: dict | None = None
    ) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        self.tool_choices.append(tool_choice)
        if not self.script:
            raise RuntimeError("FakeLLM script is exhausted.")
        turn = self.script.pop(0)
        if isinstance(turn, BaseException):  # lets tests script a failing call
            raise turn
        return turn

    async def acomplete(
        self, messages: list[dict], tools: list[dict], tool_choice: dict | None = None
    ) -> LLMResponse:
        return self.complete(messages, tools, tool_choice)


def tool_turn(*calls: tuple[str, dict]) -> LLMResponse:
    """Shortcut to script a turn where the model calls tools: tool_turn(("run_sql", {...}))."""
    return LLMResponse(
        tool_calls=[ToolCall(name=n, arguments=a, id=f"call_{i}") for i, (n, a) in enumerate(calls)]
    )
