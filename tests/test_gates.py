"""Release gates and the model comparison, on hand-made run rows."""

import json

import pytest

import compare_models
from check_gates import main, measure, newly_wrong, run_checks

GATES = {"min_accuracy": 0.8, "min_accuracy_by_lang": {"fr": 0.5}, "max_hallucination_rate": 0.05,
         "min_doc_citation_rate": 0.5, "max_failed_rate": 0.05, "max_p95_latency_ms": 5000,
         "max_cost_per_question_usd": 0.01, "max_newly_wrong": 0}


def row(i, correct=True, **extra):
    return {"id": f"q{i}", "question": f"q{i}", "correct": correct, "status": "ok",
            "answer": {"answer": "a"}, "unsupported_numbers": [], "lang": "en",
            "latency_ms": 1000.0, "cost_usd": 0.001, "prompt_tokens": 1, "completion_tokens": 1,
            "tool_calls": [], "repairs_used": 0, **extra}


def good_run():
    return [row(i) for i in range(18)] + [row(18, lang="fr"), row(19, doc_cited=True)]


def failed(rows, baseline=None):
    return [c.name for c in run_checks(rows, GATES, baseline) if not c.ok]


def test_a_good_run_passes_every_gate():
    assert failed(good_run(), good_run()) == []


@pytest.mark.parametrize(
    ("changes", "gate"),
    [
        ([row(i, correct=False) for i in range(5)], "accuracy"),
        ([row(18, lang="fr", correct=False)], "accuracy (fr)"),
        ([row(i, unsupported_numbers=["12"]) for i in range(2)], "hallucination rate"),
        ([row(19, doc_cited=False)], "document citation rate"),
        ([row(i, status="llm_error") for i in range(2)], "failed rate"),
        ([row(i, latency_ms=9000.0) for i in range(3)], "p95 latency (ms)"),
        ([row(0, cost_usd=1.0)], "cost per question (USD)"),
    ],
)
def test_each_gate_fails_on_its_own_problem(changes, gate):
    changed = {r["id"]: r for r in changes}
    assert failed([changed.get(r["id"], r) for r in good_run()]) == [gate]


def test_regressed_questions_are_named():
    now = good_run()
    now[3] = row(3, correct=False)
    assert newly_wrong(now, good_run()) == ["q3"]
    assert failed(now, good_run()) == ["newly wrong questions"]


def test_a_gate_with_nothing_to_measure_does_not_pass():
    rows = [r for r in good_run() if r["lang"] == "en" and "doc_cited" not in r]
    assert failed(rows) == ["accuracy (fr)", "document citation rate"]
    assert measure(rows)["doc_citation_rate"] is None


def test_main_writes_the_summary_and_returns_the_exit_code(tmp_path):
    run, gates, summary = tmp_path / "r.jsonl", tmp_path / "g.json", tmp_path / "s.md"
    gates.write_text(json.dumps(GATES))
    run.write_text("".join(json.dumps(r) + "\n" for r in good_run()))
    argv = [str(run), "--gates", str(gates), "--summary", str(summary)]
    assert main(argv) == 0 and "| accuracy | 1 |" in summary.read_text()
    run.write_text(json.dumps(row(0, correct=False)) + "\n")
    assert main(argv) == 1


def test_comparison_table_never_invents_a_missing_model():
    second = [{**r, "correct": r["id"] != "q0"} for r in good_run()]
    text = compare_models.table({"gemini/a": good_run(), "mistral/b": second},
                                {"groq/c": "GROQ_API_KEY is not set"})
    assert "`gemini/a` | 20 | 100.0%" in text
    assert "`mistral/b` minus `gemini/a` on 20 shared questions: -5.0 points" in text
    assert "`groq/c` | not run: GROQ_API_KEY is not set" in text


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    assert compare_models.missing_key("mistral/mistral-small-latest") == "MISTRAL_API_KEY"
    monkeypatch.setenv("MISTRAL_API_KEY", "x")
    assert compare_models.missing_key("mistral/mistral-small-latest") is None
