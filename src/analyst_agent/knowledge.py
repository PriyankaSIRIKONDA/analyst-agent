"""Correction memory: verified queries and business rules that the team approves.

When the agent gets a question wrong, someone who knows the data writes down the fix:

* a **query**: a question and the SQL that answers it correctly ("revenue means net of
  refunds" becomes a worked example), or
* a **rule**: a sentence the writer should always follow ("fiscal year starts in April").

A correction starts as ``pending``. Only an admin can ``approve`` it, and only approved
items ever reach the model, so one wrong correction cannot quietly spread. Before approval a
query's SQL must pass the same read-only check as the agent's own SQL, and the API also runs
it once against the database.

For each question, the SQL writer gets the few approved items that best match it (BM25 over
the item's words), and the run records which ones it used, so an answer can be traced back to
the correction that shaped it.

The store is a small SQLite file of its own (``KNOWLEDGE_PATH``), kept apart from the
read-only data database.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from analyst_agent.db import SqlRejected, check_read_only_sql
from analyst_agent.tools import tokenize

KINDS = ("query", "rule")
STATUSES = ("pending", "approved", "rejected")
MAX_TEXT = 4000

# Words that say nothing about which correction fits a question (English and SQL).
STOPWORDS = frozenset(
    "a an the is are was were be been of in on for to and or not what which who whom how "
    "do does did there by with from at it this that these those me my our we you show list "
    "give tell all any each per its has have select where as limit order group desc asc having join"
    .split()
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    question    TEXT NOT NULL DEFAULT '',
    sql         TEXT NOT NULL DEFAULT '',
    text        TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'pending',
    author      TEXT NOT NULL,
    reviewer    TEXT,
    created_at  TEXT NOT NULL,
    reviewed_at TEXT,
    uses        INTEGER NOT NULL DEFAULT 0
)
"""


class KnowledgeError(ValueError):
    """A correction that cannot be stored or approved, with a message fit for the user."""


@dataclass
class KnowledgeItem:
    id: int
    kind: str  # query | rule
    question: str
    sql: str
    text: str  # the rule, or an optional note on a query
    status: str  # pending | approved | rejected
    author: str
    reviewer: str | None
    created_at: str
    reviewed_at: str | None
    uses: int

    def to_dict(self) -> dict:
        return asdict(self)

    def search_text(self) -> str:
        return " ".join(part for part in (self.question, self.text, self.sql) if part)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class KnowledgeStore:
    """Pending, approved and rejected corrections in one SQLite file (or in memory)."""

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ writing

    def propose(
        self,
        kind: str,
        *,
        author: str,
        question: str = "",
        sql: str = "",
        text: str = "",
    ) -> KnowledgeItem:
        """Store a new correction as pending. A query needs a question and read-only SQL;
        a rule needs its text."""
        question, sql, text = question.strip(), sql.strip(), text.strip()
        if kind not in KINDS:
            raise KnowledgeError(f"kind must be one of {', '.join(KINDS)}.")
        if any(len(v) > MAX_TEXT for v in (question, sql, text)):
            raise KnowledgeError(f"Each field is limited to {MAX_TEXT} characters.")
        if kind == "query":
            if not question or not sql:
                raise KnowledgeError("A query correction needs a question and its SQL.")
            try:
                sql = check_read_only_sql(sql)
            except SqlRejected as exc:
                raise KnowledgeError(str(exc)) from exc
        elif not text:
            raise KnowledgeError("A rule needs its text.")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO knowledge (kind, question, sql, text, author, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (kind, question, sql, text, author, _now()),
            )
        return self.get(cursor.lastrowid)

    def review(self, item_id: int, *, reviewer: str, approve: bool) -> KnowledgeItem:
        """Approve or reject a pending correction. An approved item can later be rejected
        (withdrawn); a rejected one stays rejected: propose it again instead."""
        item = self.get(item_id)
        if item is None:
            raise KnowledgeError(f"No correction {item_id}.")
        if item.status == "rejected":
            raise KnowledgeError(f"Correction {item_id} was rejected; propose it again instead.")
        if approve and item.status == "approved":
            return item
        status = "approved" if approve else "rejected"
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE knowledge SET status = ?, reviewer = ?, reviewed_at = ? WHERE id = ?",
                (status, reviewer, _now(), item_id),
            )
        return self.get(item_id)

    def approve(self, item_id: int, *, reviewer: str) -> KnowledgeItem:
        return self.review(item_id, reviewer=reviewer, approve=True)

    def reject(self, item_id: int, *, reviewer: str) -> KnowledgeItem:
        return self.review(item_id, reviewer=reviewer, approve=False)

    def record_use(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE knowledge SET uses = uses + 1 WHERE id = ?", [(i,) for i in ids]
            )

    # ------------------------------------------------------------------ reading

    def get(self, item_id: int) -> KnowledgeItem | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM knowledge WHERE id = ?", (item_id,)).fetchone()
        return KnowledgeItem(**dict(row)) if row else None

    def list(self, status: str | None = None) -> list[KnowledgeItem]:
        if status is not None and status not in STATUSES:
            raise KnowledgeError(f"status must be one of {', '.join(STATUSES)}.")
        query = "SELECT * FROM knowledge"
        args: tuple = ()
        if status:
            query += " WHERE status = ?"
            args = (status,)
        with self._lock:
            rows = self._conn.execute(query + " ORDER BY id", args).fetchall()
        return [KnowledgeItem(**dict(r)) for r in rows]

    def search(self, question: str, k: int = 4, min_score: float = 1.2) -> list[KnowledgeItem]:
        """The approved items that best match the question, best first.

        BM25 over each item's question, text and SQL, stop words left out. The idf is smoothed
        so that it stays positive in a small store (every word counts for at least ~0.7).
        Items scoring under `min_score` are left out, so an unrelated correction does not reach
        the writer just because it exists: in practice two shared content words are needed.
        """
        approved = self.list("approved")
        if not approved or k <= 0:
            return []
        terms = content_words(question)
        docs = [Counter(content_words(item.search_text())) for item in approved]
        lengths = [sum(d.values()) for d in docs]
        avg = sum(lengths) / len(docs)
        freq: Counter = Counter()
        for d in docs:
            freq.update(d.keys())
        n, k1, b = len(docs), 1.5, 0.75
        scored = []
        for item, counts, length in zip(approved, docs, lengths, strict=True):
            norm = 1 - b + b * length / max(avg, 1e-9)
            score = 0.0
            for term in set(terms):
                tf = counts.get(term, 0)
                if tf:
                    idf = math.log(1 + (n + 1) / (freq[term] + 0.5))
                    score += idf * tf * (k1 + 1) / (tf + k1 * norm)
            if score >= min_score:
                scored.append((score, item.id, item))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [item for _, _, item in scored[:k]]


def content_words(text: str) -> list[str]:
    """The question's words minus stop words, normalised like the docs search (tokenize)."""
    kept = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    return tokenize(" ".join(kept))


def format_for_prompt(items: list[KnowledgeItem]) -> str:
    """The block the SQL writer sees. Empty when nothing matched."""
    if not items:
        return ""
    rules = [i for i in items if i.kind == "rule"]
    queries = [i for i in items if i.kind == "query"]
    lines = ["Verified by your team (follow these; adapt an example only if it fits):"]
    for item in rules:
        lines.append(f"- Rule: {item.text}")
    for item in queries:
        note = f"\n  Note: {item.text}" if item.text else ""
        lines.append(f"- Example question: {item.question}\n  SQL: {item.sql}{note}")
    return "\n".join(lines)
