"""The retrieval eval script, on the offline BM25 store."""

from pathlib import Path

from analyst_agent.tools import DocsIndex
from run_rag_eval import evaluate, first_relevant_rank, load_gold, main

ROOT = Path(__file__).resolve().parents[1]


def test_first_relevant_rank():
    hits = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert first_relevant_rank(hits, ["b", "c"]) == 2
    assert first_relevant_rank(hits, ["z"]) is None


def test_metrics_on_a_tiny_store():
    store = DocsIndex(["refund policy five days", "shipping by dhl"], ids=["r#0", "s#0"])
    gold = [
        {"id": "q1", "question": "refund", "relevant": ["r#0"]},
        {"id": "q2", "question": "dhl shipping", "relevant": ["s#0"]},
        {"id": "q3", "question": "warranty", "relevant": ["w#0"]},
    ]
    report = evaluate(store, gold, k=2)
    assert report["hit_at_1"] == round(2 / 3, 4) and report["recall_at_k"] == round(2 / 3, 4)
    assert [m["id"] for m in report["misses"]] == ["q3"]


def test_gold_points_to_real_sections_and_gate_passes(tmp_path):
    ids = set(DocsIndex.from_file(ROOT / "data" / "docs").ids)
    gold = load_gold(ROOT / "eval" / "rag_gold.jsonl")
    assert all(set(g["relevant"]) <= ids for g in gold)
    out = tmp_path / "rag.json"
    assert main(["--min-recall", "0.9", "--out", str(out)]) == 0
    assert out.exists()
    assert main(["--min-recall", "1.01"]) == 1
