"""Tests for the LiteLLM wrapper: rate limiting and retries, with no network."""

from types import SimpleNamespace

import litellm
import pytest

from analyst_agent.llm import RETRY_BACKOFF_S, LiteLLMClient


def _response():
    message = SimpleNamespace(content="hi", tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


@pytest.fixture
def sleeps(monkeypatch):
    """Record every sleep instead of waiting."""
    calls = []
    monkeypatch.setattr("analyst_agent.llm.time.sleep", calls.append)
    monkeypatch.setattr(litellm, "completion_cost", lambda **kw: 0.0)
    return calls


def test_retries_with_backoff_then_succeeds(monkeypatch, sleeps):
    outcomes = [
        litellm.RateLimitError("slow down", "mistral", "m"),
        litellm.InternalServerError("boom", "mistral", "m"),
        _response(),
    ]
    seen = []

    def fake_completion(**kwargs):
        seen.append(kwargs)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(litellm, "completion", fake_completion)
    result = LiteLLMClient(model="m").complete([], [])
    assert result.content == "hi"
    assert sleeps == [2, 4]
    assert all(kw["num_retries"] == 0 for kw in seen)


def test_gives_up_after_five_retries(monkeypatch, sleeps):
    def always_fail(**kwargs):
        raise litellm.RateLimitError("slow down", "mistral", "m")

    monkeypatch.setattr(litellm, "completion", always_fail)
    with pytest.raises(litellm.RateLimitError):
        LiteLLMClient(model="m").complete([], [])
    assert sleeps == list(RETRY_BACKOFF_S)


def test_other_errors_are_not_retried(monkeypatch, sleeps):
    def bad_request(**kwargs):
        raise ValueError("bad")

    monkeypatch.setattr(litellm, "completion", bad_request)
    with pytest.raises(ValueError):
        LiteLLMClient(model="m").complete([], [])
    assert sleeps == []


def test_min_interval_spaces_consecutive_calls(monkeypatch, sleeps):
    clock = iter([100.0, 100.2, 100.2])  # first call, then the gap check and stamp of the second
    monkeypatch.setattr("analyst_agent.llm.time.monotonic", lambda: next(clock))
    monkeypatch.setattr(litellm, "completion", lambda **kw: _response())
    client = LiteLLMClient(model="m", min_interval_s=1.0)
    client.complete([], [])
    client.complete([], [])
    assert sleeps == [pytest.approx(0.8)]


def test_real_litellm_call_path_runs_offline(monkeypatch):
    """Go through the real litellm.completion with a mocked answer (no network).

    The other tests replace litellm.completion, so they cannot see problems inside it,
    such as LiteLLM importing an optional package that is not installed.
    """
    real_completion = litellm.completion
    monkeypatch.setattr(
        litellm, "completion", lambda **kw: real_completion(mock_response="ok", **kw)
    )
    monkeypatch.setattr(litellm, "completion_cost", lambda **kw: 0.0)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "list_tables",
                "description": "List the tables.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    ]
    client = LiteLLMClient(model="gemini/gemini-3.5-flash-lite")
    response = client.complete([{"role": "user", "content": "hi"}], tools)
    assert response.content == "ok"


def test_tool_choice_is_sent_only_when_given(monkeypatch, sleeps):
    seen = []
    monkeypatch.setattr(litellm, "completion", lambda **kw: seen.append(kw) or _response())
    client = LiteLLMClient(model="m")
    client.complete([], [])
    client.complete([], [], tool_choice={"type": "function", "function": {"name": "final_answer"}})
    assert "tool_choice" not in seen[0]
    assert seen[1]["tool_choice"]["function"]["name"] == "final_answer"


def test_litellm_maps_a_forced_tool_for_gemini():
    """The forced last step relies on LiteLLM turning tool_choice into Gemini's mode ANY."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    from analyst_agent.agent import FORCE_FINAL_ANSWER

    config = VertexGeminiConfig().map_tool_choice_values(
        "gemini-3.5-flash-lite", FORCE_FINAL_ANSWER
    )
    calling = config["functionCallingConfig"]
    assert calling["mode"] == "ANY"
    assert calling["allowed_function_names"] == ["final_answer"]


def test_a_local_server_url_is_sent_for_the_main_model_only(monkeypatch, sleeps):
    """MODEL_API_BASE points the main model at llama.cpp or vLLM; the fallback keeps its own."""
    monkeypatch.setenv("MODEL_API_BASE", "http://localhost:8080/v1")
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    seen = []

    def fake_completion(**kw):
        seen.append(kw)
        if kw["model"] == "openai/qwen":
            raise litellm.InternalServerError("down", "openai", "qwen")
        return _response()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    client = LiteLLMClient(model="openai/qwen", fallback_model="groq/y", backoff_s=())
    client.complete([], [])
    assert seen[0]["api_base"] == "http://localhost:8080/v1"
    assert seen[0]["api_key"] == "local"  # the OpenAI client needs some key
    assert "api_base" not in seen[1] and "api_key" not in seen[1]


def test_no_server_url_means_the_provider_default(monkeypatch, sleeps):
    monkeypatch.delenv("MODEL_API_BASE", raising=False)
    seen = []
    monkeypatch.setattr(litellm, "completion", lambda **kw: seen.append(kw) or _response())
    LiteLLMClient(model="gemini/x").complete([], [])
    assert "api_base" not in seen[0] and "api_key" not in seen[0]
