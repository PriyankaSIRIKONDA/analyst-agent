"""The audit log and the approval requests, on SQLite and (with TEST_DATABASE_URL) on Postgres."""

import os
import threading

import pytest

from analyst_agent import store as store_module
from analyst_agent.store import AppStore


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "sqlite":
        opened = AppStore(tmp_path / "app.db")
    else:
        url = os.getenv("TEST_DATABASE_URL")
        if not url:
            pytest.skip("TEST_DATABASE_URL is not set")
        import psycopg

        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("DROP SCHEMA IF EXISTS app CASCADE")
        opened = AppStore(url)
    yield opened
    opened.close()


def tamper(store, sql):
    with store._write() as run:
        run(sql)


def test_entries_are_masked_and_listed_newest_first(store):
    for i in range(3):
        store.audit("ask", actor="alice", role="analyst", detail={"question": f"{i} a@b.co"})
    store.audit("ask", actor="bob", workspace="other")
    entries = store.audit_entries()
    assert [e["detail"]["question"] for e in entries] == ["2 [email]", "1 [email]", "0 [email]"]
    assert "hash" not in entries[0]
    page = store.audit_entries(limit=1, before=entries[0]["id"])
    assert page[0]["id"] == entries[1]["id"]


def test_a_changed_or_removed_entry_breaks_the_chain(store):
    for i in range(4):
        store.audit("ask", actor=f"user{i}")
    assert store.verify_audit() == (4, None)
    second = store.audit_entries()[2]["id"]
    tamper(store, f"UPDATE audit SET actor = 'nobody' WHERE id = {second}")
    assert store.verify_audit() == (1, second)
    tamper(store, f"DELETE FROM audit WHERE id = {second}")
    assert store.verify_audit()[1] is not None


def test_parallel_writers_keep_one_chain(store):
    def write():
        for _ in range(10):
            store.audit("ask", actor="a")

    threads = [threading.Thread(target=write) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert store.verify_audit() == (50, None)


def test_only_the_first_decision_counts(store):
    item = store.request_approval(requester="ana", role="manager", thread="t", question="q",
                                  sql="SELECT 1", reasons=["It is expensive."])
    assert item["status"] == "pending" and item["reasons"] == ["It is expensive."]
    assert store.decide(item["id"], reviewer="bob", approved=True) is True
    assert store.decide(item["id"], reviewer="eve", approved=False) is False
    assert store.approval(item["id"])["reviewer"] == "bob"
    assert store.approvals(status="pending") == [] and len(store.approvals(requester="ana")) == 1
    assert store.approvals(requester="bob") == [] and store.approval("missing") is None


def test_verify_command(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("APP_DB_PATH", str(tmp_path / "app.db"))
    opened = AppStore.from_env()
    opened.audit("ask", actor="a")
    assert store_module.main(["verify"]) == 0
    tamper(opened, "UPDATE audit SET status = 'x'")
    opened.close()
    assert store_module.main(["verify"]) == 1
    assert "BROKEN at entry 1" in capsys.readouterr().out
