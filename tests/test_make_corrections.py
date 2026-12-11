"""The correction-memory eval: the split, the stores it writes, and run_eval --knowledge."""

import json

import pytest

from analyst_agent.knowledge import KnowledgeStore
from make_corrections import make_corrections, split_ids
from run_eval import load_gold, parse_args, run_all


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_split_is_stratified_disjoint_and_repeatable():
    items = [{"id": f"q{i}", "difficulty": "easy" if i < 10 else "hard"} for i in range(20)]
    fix, held = split_ids(items, 0.5, seed=3)
    assert set(fix).isdisjoint(held) and len(fix) + len(held) == 20
    assert sum(i in fix for i in (f"q{n}" for n in range(10))) == 5  # half of each level
    assert split_ids(items, 0.5, seed=3) == (fix, held)
    assert split_ids(items, 0.5, seed=4) != (fix, held)
    with pytest.raises(ValueError):
        split_ids(items, 1.0, seed=3)


def test_only_wrong_fix_set_answers_become_approved_corrections(tmp_path):
    gold = load_gold(parse_args([]).gold)
    fix, held = split_ids(gold, 0.5, seed=7)
    wrong = {fix[0], fix[1], held[0]}  # a held-out failure must never be corrected
    baseline = {item["id"]: {"id": item["id"], "correct": item["id"] not in wrong}
                for item in gold}
    summary = make_corrections(gold, baseline, tmp_path, 0.5, 7)
    assert summary["corrected_ids"] == [fix[0], fix[1]]
    assert summary["stores"] == ["default.db"]
    store = KnowledgeStore(tmp_path / "default.db")
    items = store.list()
    assert [i.status for i in items] == ["approved", "approved"]
    by_id = {g["id"]: g for g in gold}
    assert {i.sql for i in items} == {by_id[fix[0]]["gold_sql"], by_id[fix[1]]["gold_sql"]}
    store.close()
    assert (tmp_path / "fix_ids.txt").read_text().split() == fix


def test_run_eval_uses_the_corrections_and_records_them(tmp_path):
    base = tmp_path / "run_base.jsonl"
    run_all(parse_args(["--oracle", "--engine", "graph", "--out", str(base)]))
    rows = _rows(base)
    gold = load_gold(parse_args([]).gold)
    fix, _ = split_ids(gold, 0.5, seed=7)
    for row in rows:  # pretend the fix-set answers were wrong
        row["correct"] = row["id"] not in fix
    knowledge = tmp_path / "knowledge"
    make_corrections(gold, {r["id"]: r for r in rows}, knowledge, 0.5, 7)

    out = tmp_path / "run_corrected.jsonl"
    run_all(parse_args(["--oracle", "--engine", "graph", "--knowledge", str(knowledge),
                        "--out", str(out)]))
    corrected = _rows(out)
    assert all(r["config"]["knowledge"] == "knowledge" for r in corrected)
    assert all(r["correct"] for r in corrected)  # the oracle stays at 100%
    assert any(r["knowledge_used"] for r in corrected)  # similar questions matched a fix


def test_knowledge_needs_the_graph_engine_and_a_folder(tmp_path):
    with pytest.raises(SystemExit):
        run_all(parse_args(["--oracle", "--knowledge", str(tmp_path), "--limit", "1"]))
    with pytest.raises(SystemExit):
        run_all(parse_args(["--oracle", "--engine", "graph", "--limit", "1",
                            "--knowledge", str(tmp_path / "missing")]))
