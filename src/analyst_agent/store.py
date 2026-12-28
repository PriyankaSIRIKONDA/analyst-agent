"""The app's own records: the audit log and the approval requests.

Kept in Postgres (schema ``app``) when DATABASE_URL is set, else in a SQLite file. Both behave the
same, so tests and a small install need no server. The business data is never written here, only
who asked what: the text of a question and its SQL, with personal data masked.

The audit log is append-only and tamper-evident. Each entry stores a hash of its content and of the
entry before it, so changing or deleting one breaks the chain from there on:

    python -m analyst_agent.store verify        # exit 1 and the first broken entry
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from analyst_agent.pii import mask_any

ROOT = Path(__file__).resolve().parents[2]
GENESIS = "0" * 64

# {id}: how each database numbers rows. Everything else is the same SQL.
_TABLES = (
    """CREATE TABLE IF NOT EXISTS audit (
        id {id}, at TEXT NOT NULL, workspace TEXT NOT NULL, actor TEXT NOT NULL,
        role TEXT NOT NULL, action TEXT NOT NULL, status TEXT NOT NULL,
        request_id TEXT NOT NULL, detail TEXT NOT NULL,
        prev_hash TEXT NOT NULL, hash TEXT NOT NULL UNIQUE)""",
    """CREATE TABLE IF NOT EXISTS approvals (
        id TEXT PRIMARY KEY, at TEXT NOT NULL, workspace TEXT NOT NULL,
        requester TEXT NOT NULL, role TEXT NOT NULL, thread TEXT NOT NULL,
        question TEXT NOT NULL, sql TEXT NOT NULL, reasons TEXT NOT NULL,
        status TEXT NOT NULL, reviewer TEXT, decided_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS usage (
        month TEXT NOT NULL, actor TEXT NOT NULL, questions INTEGER NOT NULL,
        cost_usd DOUBLE PRECISION NOT NULL, unpriced INTEGER NOT NULL,
        PRIMARY KEY (month, actor))""",
)
_AUDIT_FIELDS = ("at", "workspace", "actor", "role", "action", "status", "request_id", "detail")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def entry_hash(prev_hash: str, entry: dict) -> str:
    content = json.dumps([prev_hash, *(entry[f] for f in _AUDIT_FIELDS)], ensure_ascii=False)
    return hashlib.sha256(content.encode()).hexdigest()


class AppStore:
    """One object for the app's tables. ``target`` is a SQLite path or a postgresql:// URL."""

    def __init__(self, target: str | Path = ":memory:"):
        target = str(target)
        self.postgres = target.startswith(("postgresql://", "postgres://"))
        self._lock = threading.Lock()
        if self.postgres:
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            self._pool = ConnectionPool(
                target, min_size=1, max_size=4, open=False,
                kwargs={"row_factory": dict_row, "options": "-c search_path=app",
                        "application_name": "analyst-app"},
            )
            self._pool.open(wait=True, timeout=30)
            identity = "BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY"
        else:
            if target != ":memory:":
                Path(target).parent.mkdir(parents=True, exist_ok=True)
            # isolation_level=None: transactions are opened by _write, not by the driver
            self._conn = sqlite3.connect(target, check_same_thread=False, isolation_level=None)
            self._conn.row_factory = sqlite3.Row
            identity = "INTEGER PRIMARY KEY AUTOINCREMENT"
        with self._write() as run:
            if self.postgres:
                run("CREATE SCHEMA IF NOT EXISTS app")
            for table in _TABLES:
                run(table.replace("{id}", identity))

    @classmethod
    def from_env(cls) -> AppStore:
        """DATABASE_URL, else the file APP_DB_PATH (default data/app.db)."""
        return cls(os.getenv("DATABASE_URL")
                   or ROOT / (os.getenv("APP_DB_PATH") or "data/app.db"))

    def close(self) -> None:
        if self.postgres:
            self._pool.close()
        else:
            self._conn.close()

    @contextmanager
    def _write(self):
        """One transaction, one writer at a time (across processes too). Yields run(sql, args)."""
        if self.postgres:
            with self._pool.connection() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(727274)")
                yield lambda sql, args=(): conn.execute(sql.replace("?", "%s"), args)
            return
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn.execute
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def _read(self, sql: str, args: tuple = ()) -> list[dict]:
        if self.postgres:
            with self._pool.connection() as conn:
                return list(conn.execute(sql.replace("?", "%s"), args).fetchall())
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    # ------------------------------------------------------------------ audit

    def audit(self, action: str, *, actor: str, role: str = "", workspace: str = "default",
              status: str = "ok", request_id: str = "", detail: dict | None = None) -> None:
        """Append one entry. Personal data in `detail` is masked here, so no caller can forget."""
        entry = {
            "at": now(), "workspace": workspace, "actor": actor, "role": role, "action": action,
            "status": status, "request_id": request_id,
            "detail": json.dumps(mask_any(detail or {}), ensure_ascii=False, default=str),
        }
        with self._write() as run:
            last = run("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
            prev = last["hash"] if last else GENESIS
            run(
                f"INSERT INTO audit ({', '.join(_AUDIT_FIELDS)}, prev_hash, hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*(entry[f] for f in _AUDIT_FIELDS), prev, entry_hash(prev, entry)),
            )

    def audit_entries(self, workspace: str = "default", limit: int = 100,
                      before: int | None = None) -> list[dict]:
        """Newest first. `before` is the id of the last entry of the previous page."""
        rows = self._read(
            "SELECT * FROM audit WHERE workspace = ? AND id < ? ORDER BY id DESC LIMIT ?",
            (workspace, before if before is not None else 2**62, limit),
        )
        return [
            {k: v for k, v in r.items() if k not in ("prev_hash", "hash")}
            | {"detail": json.loads(r["detail"])}
            for r in rows
        ]

    def verify_audit(self) -> tuple[int, int | None]:
        """(entries checked, id of the first entry that breaks the chain or None).

        Entries cut from the end leave no trace inside the table: compare the count and the last
        hash with a copy kept elsewhere to detect that."""
        prev, count = GENESIS, 0
        for row in self._read("SELECT * FROM audit ORDER BY id"):
            if row["prev_hash"] != prev or row["hash"] != entry_hash(prev, row):
                return count, row["id"]
            prev, count = row["hash"], count + 1
        return count, None

    # ------------------------------------------------------------------ usage

    def add_usage(self, actor: str, cost_usd: float | None, questions: int = 1) -> None:
        """Count one question. `cost_usd` None: the model has no known price."""
        with self._write() as run:
            run(
                "INSERT INTO usage (month, actor, questions, cost_usd, unpriced) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (month, actor) DO UPDATE SET "
                "questions = usage.questions + excluded.questions, "
                "cost_usd = usage.cost_usd + excluded.cost_usd, "
                "unpriced = usage.unpriced + excluded.unpriced",
                (now()[:7], actor, questions, cost_usd or 0.0, int(cost_usd is None)),
            )

    def usage(self, month: str | None = None) -> list[dict]:
        """One row per user for a month (``2026-12``, default the current one, UTC)."""
        return self._read("SELECT * FROM usage WHERE month = ? ORDER BY cost_usd DESC, actor",
                          (month or now()[:7],))

    def month_cost(self) -> float:
        rows = self._read("SELECT SUM(cost_usd) AS total FROM usage WHERE month = ?",
                          (now()[:7],))
        return float(rows[0]["total"] or 0.0)

    # ------------------------------------------------------------------ approvals

    def request_approval(self, *, requester: str, role: str, thread: str, question: str, sql: str,
                         reasons: list[str], workspace: str = "default") -> dict:
        item = uuid.uuid4().hex
        with self._write() as run:
            run(
                "INSERT INTO approvals (id, at, workspace, requester, role, thread, question, "
                "sql, reasons, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')",
                (item, now(), workspace, requester, role, thread, question, sql,
                 json.dumps(reasons)),
            )
        return self.approval(item)

    def approval(self, item_id: str) -> dict | None:
        rows = self._read("SELECT * FROM approvals WHERE id = ?", (item_id,))
        return {**rows[0], "reasons": json.loads(rows[0]["reasons"])} if rows else None

    def approvals(self, workspace: str = "default", *, requester: str | None = None,
                  status: str | None = None, limit: int = 100) -> list[dict]:
        sql, args = "SELECT * FROM approvals WHERE workspace = ?", [workspace]
        if requester is not None:
            sql, args = sql + " AND requester = ?", [*args, requester]
        if status is not None:
            sql, args = sql + " AND status = ?", [*args, status]
        rows = self._read(sql + " ORDER BY at DESC LIMIT ?", (*args, limit))
        return [{**r, "reasons": json.loads(r["reasons"])} for r in rows]

    def decide(self, item_id: str, *, reviewer: str, approved: bool) -> bool:
        """Record a decision. False if someone else decided first: only one decision counts."""
        with self._write() as run:
            changed = run(
                "UPDATE approvals SET status = ?, reviewer = ?, decided_at = ? "
                "WHERE id = ? AND status = 'pending'",
                ("approved" if approved else "rejected", reviewer, now(), item_id),
            ).rowcount
        return changed == 1

    def expire(self, item_id: str) -> None:
        """The waiting query is gone (the server restarted without a saved conversation)."""
        with self._write() as run:
            run("UPDATE approvals SET status = 'expired' WHERE id = ?", (item_id,))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["verify"]:
        print("usage: python -m analyst_agent.store verify", file=sys.stderr)
        return 2
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    store = AppStore.from_env()
    try:
        count, broken = store.verify_audit()
    finally:
        store.close()
    if broken is not None:
        print(f"BROKEN at entry {broken}: it was changed, or the one before it was removed.")
        return 1
    print(f"OK: {count} entries, chain intact.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
