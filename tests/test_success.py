"""The success metric: signatures, follow-ups, result matching, labels, and the API."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from analyst_agent.db import Database
from analyst_agent.store import AppStore
from analyst_agent.success import (
    WINDOW,
    agreement,
    close,
    compare_results,
    labelled,
    report,
    signature,
)
from run_success import judge
from test_access import Server, ask

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize(("one", "other"), [
    ("SELECT COUNT(*) FROM orders", "select count(*) as n from orders o"),
    ("SELECT SUM(a * b) FROM t", "SELECT ROUND(SUM(t.b * t.a), 2) AS total FROM t"),
    ("SELECT x, COUNT(*) FROM t WHERE y = 1 AND z > 2 GROUP BY x",
     "SELECT COUNT(*), t.x AS k FROM t WHERE 2 < z AND (y = 1) GROUP BY k"),
    ("SELECT x, COUNT(*) FROM t GROUP BY x", "SELECT x, COUNT(*) FROM t GROUP BY 1 ORDER BY 2"),
    ("SELECT COUNT(*) FROM t WHERE c IN ('a')", "SELECT COUNT(*) FROM t WHERE c = 'a'"),
])
def test_two_spellings_have_one_signature(one, other):
    assert signature(one) == signature(other)


@pytest.mark.parametrize(("one", "other"), [
    ("SELECT COUNT(*) FROM orders", "SELECT COUNT(*) FROM customers"),
    ("SELECT COUNT(*) FROM t WHERE y = 2023", "SELECT COUNT(*) FROM t WHERE y = 2024"),
    ("SELECT COUNT(*) FROM t", "SELECT COUNT(DISTINCT c) FROM t"),
    ("SELECT SUM(a) FROM t", "SELECT AVG(a) FROM t"),
    ("SELECT a FROM t ORDER BY b LIMIT 5", "SELECT a FROM t ORDER BY b LIMIT 10"),
    ("SELECT strftime('%Y', d), COUNT(*) FROM t GROUP BY 1",
     "SELECT strftime('%Y-%m', d), COUNT(*) FROM t GROUP BY 1"),
])
def test_another_question_has_another_signature(one, other):
    assert signature(one) != signature(other)


def test_a_time_grain_means_the_same_in_both_databases():
    sqlite = signature("SELECT strftime('%Y-%m', d) AS m, COUNT(*) FROM t GROUP BY m", "sqlite")
    for spelling in ("date_trunc('month', d)", "to_char(d, 'YYYY-MM')",
                     "date_trunc('month', d)::date"):
        query = f"SELECT {spelling} AS m, COUNT(*) FROM t GROUP BY m"
        assert signature(query, "postgres").groups == sqlite.groups == {"month(d)"}, spelling


def table(columns, *rows, **more):
    return {"columns": columns, "rows": [list(r) for r in rows], **more}


KV = ["country", "n"]


@pytest.mark.parametrize(("one", "other", "expected"), [
    (table(["n"], [5]), table(["total"], [5.0]), "same"),
    (table(["avg"], [43.7156]), table(["avg"], [43.72]), "same"),
    (table(["avg"], [43.7156]), table(["avg"], [43.79]), "different"),
    (table(["n"], [1]), table(["n"], [1.4]), "different"),
    (table(["n"], [12034]), table(["n"], [12034.4]), "same"),
    (table(["share"], [0.1364]), table(["percent"], [13.64]), "same_other_shape"),
    (table(["n"], [3]), table(["n"], [300]), "different"),
    (table(KV, ["France", 2], ["Spain", 1]), table(KV, ["france ", 2], ["Spain", 1]), "same"),
    (table(KV, ["France", 2], ["Spain", 1]), table(KV, ["Spain", 1], ["France", 2]),
     "same_other_shape"),
    (table(KV, ["France", 2], ["Spain", 1]), table(["n", "country"], [2, "France"], [1, "Spain"]),
     "same"),
    # the same numbers on the wrong countries
    (table(KV, ["France", 2], ["Spain", 1]), table(KV, ["France", 1], ["Spain", 2]), "different"),
    (table(KV, ["France", 2], ["Spain", 1]), table(KV, ["France", 2]), "different"),
    (table(KV, ["France", 2], ["Spain", 1]),
     table(["country", "n", "share"], ["France", 2, 0.66], ["Spain", 1, 0.33]), "same_other_shape"),
    (table(["y", "n"], ["2023", 7], ["2024", 9]), table(["n2023", "n2024"], [7, 9]),
     "same_other_shape"),
    (table(["d"], ["2024-01-01"]), table(["d"], ["2024-01-01T00:00:00"]), "same"),
    (table(["n"]), table(["n"]), "same"),
    (table(["n"]), table(["n"], [0]), "different"),
    (table(["n"], [5], truncated=True), table(["n"], [5]), "unknown"),
    (None, table(["n"], [5]), "unknown"),
])
def test_compare_results(one, other, expected):
    assert compare_results(one, other) == expected
    assert compare_results(other, one) == expected


def test_precision_is_the_one_shown():
    assert close(0.123, 0.12) and close(1234.5678, 1234.6) and not close(0.123, 0.13)


def test_the_query_says_which_column_is_a_key():
    """A year is a number, and still a key."""
    sql = "SELECT strftime('%Y', d) + 0 AS period, COUNT(*) AS n FROM t GROUP BY 1"
    one = table(["period", "n"], [2023, 5], [2024, 6])
    other = table(["period", "n"], [2023, 6], [2024, 5])
    assert compare_results(one, other, sql, sql) == "different"


def test_scripted_conversations():
    """eval/run_success.py. The misses are known and described in docs/success-metric.md."""
    db = Database(ROOT / "data" / "demo.db")
    lines = (ROOT / "eval" / "conversations.jsonl").read_text("utf-8").splitlines()
    missed = {c["id"] for c in map(json.loads, lines) if judge(c, db)["label"] != c["label"]}
    assert missed == {"wide-instead-of-long", "extra-column", "gave-up-on-words"}


# ------------------------------------------------------------------------- the store


def add(store, minutes, question, sql="SELECT COUNT(*) FROM t", rows=((5,),), actor="ann", **more):
    return store.add_turn(
        actor=actor, question=question, sql=sql, at=T0 + timedelta(minutes=minutes),
        **{"status": "ok", "result": table(["n"], *rows), **more})


def labels(store, now=T0 + timedelta(hours=2)):
    turns = [t for t in store.turns(days=10_000)]
    return {t.question: name for t, name in labelled(turns, now)}


def test_labels_through_the_store():
    store = AppStore()
    add(store, 0, "How many orders?")
    add(store, 1, "how many orders are there?", "SELECT COUNT(*) AS n FROM t AS x")  # same again
    add(store, 30, "How many returns?", rows=[(7,)])
    add(store, 31, "No, that's wrong", "SELECT COUNT(*) FROM t WHERE r = 1", rows=[(2,)])
    add(store, 60, "Broken", status="sql_error", result=None, sql="")
    add(store, 61, "How many orders?", actor="bob")  # somebody else: not a repeat
    assert labels(store) == {
        "How many orders?": "unknown",  # bob's, the later one; ann's is checked below
        "how many orders are there?": "unknown", "How many returns?": "correctness_failure",
        "No, that's wrong": "unknown", "Broken": "correctness_failure",
    }
    assert [n for t, n in labelled(store.turns(10_000)) if t.actor == "ann"][0] == "trust_failure"


def test_feedback_beats_the_guess_and_belongs_to_the_person():
    store = AppStore()
    first = add(store, 0, "How many orders?")
    add(store, 1, "How many orders do we have?")
    assert not store.rate(first.id, "bob", "helpful") and not store.rate("nope", "ann", "helpful")
    assert labels(store)["How many orders?"] == "trust_failure"
    assert store.rate(first.id, "ann", "wrong")
    assert labels(store)["How many orders?"] == "correctness_failure"


def test_rows_are_forgotten_after_the_window():
    store = AppStore()
    add(store, 0, "Mail a@b.fr?", rows=[("x@y.fr",)])
    (row,) = store._read("SELECT question, result FROM turns")
    assert "@" not in row["question"] and "@" not in row["result"]
    add(store, WINDOW.total_seconds() / 60 + 1, "Other")
    assert [bool(r["result"]) for r in store._read("SELECT result FROM turns ORDER BY at")] == [
        False, True]
    store.turns()  # a report clears them too, without waiting for the next question
    assert not any(r["result"] for r in store._read("SELECT result FROM turns"))


def test_the_report_counts_silence_apart():
    store = AppStore()
    for i in range(4):
        add(store, i * 20, f"Question {i}", f"SELECT COUNT(*) FROM t{i}")
    out = report(store.turns(10_000), T0 + timedelta(hours=3))
    assert out["without_asking_again"]["share"] == 1.0 and out["confirmed"]["share"] == 0.0
    assert out["validated"] is False
    assert report([])["without_asking_again"]["share"] is None


def test_agreement_needs_enough_labels_and_few_mistakes():
    good = [("success", "success")] * 120 + [("trust_failure", "trust_failure")] * 60 + [
        ("correctness_failure", "correctness_failure")] * 40
    assert agreement(good).trusted
    assert "200 needed" in agreement(good[:150]).problems[0]
    hidden = good + [("trust_failure", "correctness_failure")] * 8
    assert any("precision" in p for p in agreement(hidden).problems)
    missed = good + [("unknown", "correctness_failure")] * 10
    assert len(agreement(missed).problems) == 2  # too few found, and the rate is off


# --------------------------------------------------------------------------- the API


def test_feedback_and_quality_over_http(tmp_path):
    import sqlite3

    path = tmp_path / "s.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE sales (id INTEGER PRIMARY KEY, amount REAL)")
    conn.execute("INSERT INTO sales VALUES (1, 10.0)")
    conn.commit()
    conn.close()
    count = "SELECT COUNT(*) AS n FROM sales"
    server = Server(path, [count, count, count])

    def rate(client, who, answer, value):
        return client.post(f"/answers/{answer}/feedback", json={"value": value},
                           headers={"X-API-Key": who}).status_code

    with TestClient(server.app) as client:
        first = ask(client, "ann").json()["answer_id"]
        second = ask(client, "ann", question="q again?").json()["answer_id"]
        assert rate(client, "max", first, "wrong") == 404  # not their answer
        assert rate(client, "ann", first, "bad") == 422
        assert rate(client, "ann", second, "helpful") == 204
        assert client.get("/quality", headers={"X-API-Key": "ann"}).status_code == 403
        out = client.get("/quality", headers={"X-API-Key": "ada"}).json()
    assert out["labels"] == {"success": 1, "correctness_failure": 0, "trust_failure": 1,
                             "unknown": 0, "open": 0}
    assert [f["label"] for f in out["failures"]] == ["trust_failure"]
    assert len(server.store.turns()) == 2
