"""The benchmark kit: checking a client's questions, running them, and the client report."""

import json

import benchmark
from analyst_agent.db import Database
from benchmark import build_report, check_questions, render_html, render_markdown

ROOT = benchmark.ROOT
DEMO_DB = ROOT / "data" / "demo.db"
EXAMPLE = ROOT / "eval" / "benchmark_example.csv"


def write_csv(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------- check


def test_example_file_checks_clean():
    result = check_questions(EXAMPLE, Database(DEMO_DB))
    assert result.errors == []
    assert len(result.rows) == 28
    assert result.rows[0]["category"] == "Simple lookups"
    assert result.rows[0]["difficulty"] == "Simple lookups"


def test_bad_rows_are_all_reported(tmp_path, db):
    path = write_csv(tmp_path / "q.csv", (
        "Question,Expected_SQL\n"
        "How many items?,SELECT COUNT(*) FROM items\n"
        "Delete them,DELETE FROM items\n"
        "Broken,SELECT nope FROM missing\n"
        "how many  ITEMS?,SELECT 1\n"
        "No sql,\n"
        ",\n"
        "Cheap items over 1000?,SELECT name FROM items WHERE price > 1000\n"
    ))
    result = check_questions(path, db)
    assert len(result.rows) == 2 and result.rows[0]["id"] == "q001"
    messages = " ".join(result.errors)
    assert "Line 3" in messages and "Only SELECT" in messages
    assert "Line 4" in messages and "fails" in messages
    assert "same question as q001" in messages
    assert "needs both" in messages
    assert len(result.errors) == 4
    assert any("no rows" in w for w in result.warnings)


def test_missing_columns_and_excel_bom(tmp_path, db):
    result = check_questions(write_csv(tmp_path / "a.csv", "q,answer\nx,y\n"), db)
    assert result.errors and "'question' column" in result.errors[0]
    bom = tmp_path / "b.csv"
    bom.write_bytes(b"\xef\xbb\xbf" + b"question,sql,category\n"
                    b"How many?,SELECT COUNT(*) FROM items,Counts\n")
    result = check_questions(bom, db)
    assert result.errors == [] and result.rows[0]["category"] == "Counts"


def test_check_writes_nothing_when_a_row_is_bad(tmp_path, db):
    path = write_csv(tmp_path / "q.csv", "question,sql\nWipe,DROP TABLE items\n")
    out = tmp_path / "gold.jsonl"
    code = benchmark.main(["check", str(path), "--db", str(db.path), "--out", str(out)])
    assert code == 1 and not out.exists()


# ----------------------------------------------------------------------- run


def test_check_then_run_on_the_example_with_no_demo_docs(tmp_path):
    gold = tmp_path / "gold.jsonl"
    assert benchmark.main(["check", str(EXAMPLE), "--db", str(DEMO_DB), "--out", str(gold)]) == 0
    out = tmp_path / "run.jsonl"
    code = benchmark.main(["run", str(gold), "--db", str(DEMO_DB), "--oracle", "--limit", "4",
                           "--out", str(out)])
    assert code == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 4 and all(r["correct"] for r in rows)
    assert all(r["config"]["use_docs"] is False for r in rows)  # never the demo shop's docs
    assert rows[0]["difficulty"] == "Simple lookups"


# -------------------------------------------------------------------- report


def row(qid, correct, category="Counts", reason="match", status="ok", model="acme-llm-x1"):
    return {
        "id": qid, "question": f"Question {qid}?", "correct": correct, "reason": reason,
        "status": status, "difficulty": category, "latency_ms": 2000.0, "cost_usd": 0.001,
        "gold_sql": f"SELECT {qid}", "answer": {"sql": "SELECT wrong"} if not correct else
        {"sql": f"SELECT {qid}"}, "config": {"model": model},
    }


def test_single_run_report_has_the_numbers_and_never_names_the_model(tmp_path):
    rows = [row("a", True), row("b", True), row("c", False, "Revenue", "result_mismatch"),
            row("d", False, "Revenue", "pred_sql_error: no such column")]
    report = build_report([rows], "Acme <Corp>", set(), when="2026-12-11")
    md, page = render_markdown(report), render_html(report)
    assert "answered 2 of 4 questions correctly (50%" in md
    assert "| Revenue | 2 | 0 (0%) |" in md and "| Counts | 2 | 2 (100%) |" in md
    assert "Ran, but gave a different result: 1" in md
    assert "Wrote a query that does not run: 1" in md
    assert "about 1.00 USD per 1,000 questions" in md
    for text in (md, page):
        assert "acme-llm" not in text.lower()
    assert "Acme &lt;Corp&gt;" in page and "<Corp>" not in page  # escaped in HTML


def test_before_and_after_report_compares_held_out_questions():
    before = [row(i, i in "ab") for i in "abcdef"]
    after = [row(i, i in "abcde") for i in "abcdef"]
    report = build_report([before, after], "Acme", exclude={"c"}, when="2026-12-11")
    md = render_markdown(report)
    assert report.held_out == 5
    assert report.fixed == ["d", "e"] and report.broke == []
    assert "Accuracy went from 40% to 80% (+40 points" in md
    assert "Compared on 5 questions that were not corrected" in md
    assert "| Before right | After right |" in md


def test_service_errors_are_named_apart(tmp_path):
    rows = [row("a", True), row("b", False, status="llm_error", reason="no_sql")]
    md = render_markdown(build_report([rows], "Acme", set(), when="2026-12-11"))
    assert "Model service error (not counted as the assistant's mistake): 1" in md


def test_report_command_writes_both_files(tmp_path):
    run = tmp_path / "run.jsonl"
    run.write_text("".join(json.dumps(r) + "\n" for r in [row("a", True), row("b", False,
                   reason="no_sql")]))
    out = tmp_path / "report"
    assert benchmark.main(["report", str(run), "--client", "Acme", "--out", str(out)]) == 0
    assert (out / "report.md").exists() and (out / "report.html").read_text().startswith(
        "<!DOCTYPE html>")
