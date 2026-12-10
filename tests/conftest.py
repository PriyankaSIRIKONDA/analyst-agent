"""Shared fixtures: a tiny SQLite database built fresh in a temp folder."""

import sqlite3

import pytest

from analyst_agent.db import Database
from analyst_agent.tools import DocsIndex, ToolBox


@pytest.fixture(autouse=True)
def no_postgres_from_the_environment(monkeypatch):
    """Tests choose their database explicitly. A SQL_DATABASE_URL or DOCS_STORE in the shell
    (or a CI step) would otherwise switch the MCP server subprocess to Postgres."""
    for name in ("SQL_DATABASE_URL", "RAG_DATABASE_URL", "DOCS_STORE", "EMBED_MODEL",
                 "RAG_MIN_SIMILARITY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def db(tmp_path) -> Database:
    """A database with one table `items` (id, name, price) holding 20 rows."""
    path = tmp_path / "tiny.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL)")
    conn.executemany(
        "INSERT INTO items VALUES (?, ?, ?)", [(i, f"item{i}", i * 1.5) for i in range(1, 21)]
    )
    conn.commit()
    conn.close()
    return Database(path)


@pytest.fixture
def toolbox(db) -> ToolBox:
    """A toolbox over the tiny database with a three-chunk docs index."""
    docs = DocsIndex(
        [
            "# Intro\nA tiny shop.",
            "## Table items\nProducts for sale. `price` is the price in euros.",
            "## Business definitions\nRevenue means the sum of price, cancelled orders excluded.",
        ]
    )
    return ToolBox(db, docs)


@pytest.fixture
def docs_file(tmp_path):
    """A docs markdown file for the tiny database (for the MCP server)."""
    path = tmp_path / "docs.md"
    path.write_text(
        "# Intro\nA tiny shop.\n\n## Table items\nProducts for sale. `price` is in euros.\n\n"
        "## Business definitions\nRevenue means the sum of price.\n",
        encoding="utf-8",
    )
    return path
