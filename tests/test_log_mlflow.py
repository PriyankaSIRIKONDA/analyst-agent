"""Tests for eval/log_mlflow.py. The parts that need MLflow are skipped when it is missing."""

import json

import pytest

from log_mlflow import main, prepare, run_params


def _rows(flags, model="openai/qwen", **config):
    return [
        {
            "id": f"q{i}",
            "question": f"question {i}",
            "correct": flag,
            "status": "ok" if flag else "max_steps",
            "latency_ms": 1000.0 + i,
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "cost_usd": None,
            "tool_calls": [{"name": "run_sql"}],
            "repairs_used": 0,
            "config": {"model": model, "engine": "loop", "examples": None, **config},
        }
        for i, flag in enumerate(flags)
    ]


def _write(tmp_path, rows, name="run.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_prepare_turns_a_run_file_into_params_and_metrics(tmp_path):
    path = _write(tmp_path, _rows([True, False, True, True]))
    rows, params, metrics = prepare(path, exclude={"q1"})
    assert len(rows) == 3
    assert params["model"] == "openai/qwen"
    assert params["examples"] == "none"
    assert params["excluded"] == "q1" and params["run_file"] == "run.jsonl"
    assert metrics["n"] == 3.0 and metrics["accuracy"] == 1.0
    assert metrics["status_ok"] == 3.0 and metrics["status_max_steps"] == 0.0
    assert "cost_usd" not in metrics  # no cost known for a local model, so nothing is logged


def test_a_file_mixing_two_configs_is_refused(tmp_path):
    rows = _rows([True]) + _rows([False], model="gemini/x")
    rows[1]["id"] = "other"
    with pytest.raises(ValueError, match="mixes rows"):
        run_params(rows, tmp_path / "mixed.jsonl")


def test_a_file_resumed_after_a_commit_logs_both_commits(tmp_path):
    rows = _rows([True, False])
    rows[0]["config"]["git_commit"] = "bbb"
    rows[1]["config"]["git_commit"] = "aaa"
    assert run_params(rows, tmp_path / "resumed.jsonl")["git_commit"] == "aaa,bbb"


def test_logs_one_mlflow_run_per_file(tmp_path, capsys):
    mlflow = pytest.importorskip("mlflow")
    first = _write(tmp_path, _rows([True, False]), "local.jsonl")
    second = _write(tmp_path, _rows([True, True], model="gemini/x"), "gemini.jsonl")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    main([str(first), str(second), "--tracking-uri", uri, "--experiment", "test"])
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["test"])
    assert sorted(runs["params.model"]) == ["gemini/x", "openai/qwen"]
    assert sorted(runs["metrics.accuracy"]) == [0.5, 1.0]
    assert "Logged" in capsys.readouterr().out
