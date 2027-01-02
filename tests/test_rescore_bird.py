"""Scoring saved BIRD runs again with corrected gold queries (eval/rescore_bird.py)."""

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from rescore_bird import build_report, plan, rescore  # noqa: E402

COUNT, TOTAL = "SELECT COUNT(*) FROM t", "SELECT SUM(x) FROM t"


@pytest.fixture
def db_dir(tmp_path):
    (tmp_path / "shop").mkdir()
    with sqlite3.connect(tmp_path / "shop" / "shop.sqlite") as con:
        con.execute("CREATE TABLE t (x INTEGER)")
        con.executemany("INSERT INTO t VALUES (?)", [(5,), (6,)])
    con.close()
    return str(tmp_path)


def score(db_dir, pred, old_key, new_key, saved, words="how many?"):
    row = {"id": "bird_1", "db_id": "shop", "gold_sql": old_key, "correct": saved,
           "answer": {"sql": pred}}
    original = {"SQL": old_key, "question": "how many?", "evidence": ""}
    corrected = {"SQL": new_key, "question": words, "evidence": ""}
    return rescore((plan(row, original, corrected), db_dir))


def test_a_corrected_key_can_make_an_answer_right_or_wrong(db_dir):
    assert score(db_dir, TOTAL, COUNT, TOTAL, saved=False)["new"] is True
    assert score(db_dir, COUNT, COUNT, TOTAL, saved=True)["new"] is False


def test_the_saved_score_stays_when_the_key_did_not_change(db_dir):
    """A question about "today" can score differently later: the verdict of that day stays."""
    row = score(db_dir, COUNT, TOTAL, TOTAL + " ; ", saved=True)
    assert not row["changed"] and row["new"] is True
    assert row["again"] is False  # and the change is visible


def test_a_corrected_key_that_does_not_run_is_not_used(db_dir):
    row = score(db_dir, COUNT, COUNT, "SELECT nothing FROM nowhere", saved=True)
    assert row["unusable"] and row["new"] is True


def test_no_answer_is_wrong_with_both_keys(db_dir):
    row = score(db_dir, None, COUNT, TOTAL, saved=False)
    assert row["old"] is False and row["new"] is False


def test_the_report_has_totals_and_no_question_ids(db_dir):
    rows = [score(db_dir, TOTAL, COUNT, TOTAL, saved=False),
            score(db_dir, COUNT, COUNT, COUNT, saved=True, words="other words")]
    report = build_report({"one": rows, "two": rows})
    assert "| one | 2 | 50.0% (1)" in report and "100.0% (2)" in report
    assert "| one | 1 | 0.0% (0)" in report  # the reworded question is left out here
    assert "| two minus one | +0.0" in report
    assert "bird_1" not in report
