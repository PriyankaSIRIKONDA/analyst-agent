"""Postgres text-to-SQL and pgvector retrieval against a real server.

Runs when TEST_DATABASE_URL (an admin URL) is set; CI starts pgvector/pgvector:pg17 for it.
The fixture creates the read-only roles, loads the demo shop data and ingests data/docs with
the offline HashEmbedder, so no API key is needed.
"""

import asyncio
import os
import sqlite3
from pathlib import Path

import pytest

from analyst_agent.graph import NOT_IN_DOCS_ANSWER, GraphAgent, GraphLimits
from analyst_agent.llm import FakeLLM, tool_turn
from analyst_agent.mcp_tools import MCPTools

ADMIN_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="needs TEST_DATABASE_URL")

ROOT = Path(__file__).resolve().parents[1]
DEMO_DB = ROOT / "data" / "demo.db"
DOCS_DIR = ROOT / "data" / "docs"


@pytest.fixture(scope="module")
def pg():
    import psycopg

    from analyst_agent import pg_setup
    from analyst_agent.rag import HashEmbedder, ingest

    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        pg_setup.setup_roles(conn)
        pg_setup.load_demo(conn, DEMO_DB)
        ingest(conn, [DOCS_DIR], HashEmbedder(), rebuild=True)
        pg_setup.grant_readers(conn)
    sql_url = pg_setup.role_url(ADMIN_URL, pg_setup.SQL_ROLE, pg_setup.role_password("analyst_sql"))
    rag_url = pg_setup.role_url(ADMIN_URL, pg_setup.RAG_ROLE, pg_setup.role_password("analyst_rag"))
    return {"sql": sql_url, "rag": rag_url}


@pytest.fixture(scope="module")
def pgdb(pg):
    from analyst_agent.pg_db import PostgresDatabase

    db = PostgresDatabase(pg["sql"])
    yield db
    db.close()


@pytest.fixture(scope="module")
def store(pg):
    from analyst_agent.rag import HashEmbedder, PgVectorStore

    s = PgVectorStore(pg["rag"], HashEmbedder())
    yield s
    s.close()


# ------------------------------------------------------------------ SQL backend


def test_demo_data_matches_sqlite(pgdb):
    src = sqlite3.connect(DEMO_DB)
    for table in ("customers", "products", "orders", "order_items"):
        (expected,) = src.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        assert pgdb.run_sql(f"SELECT COUNT(*) FROM {table}")["rows"] == [[expected]]
    src.close()


def test_schema_helpers_show_types_keys_and_samples(pgdb):
    assert pgdb.list_tables() == ["customers", "order_items", "orders", "products"]
    info = pgdb.describe_table("order_items")
    cols = {c["name"]: c for c in info["columns"]}
    assert cols["order_item_id"]["primary_key"] and not cols["order_id"]["primary_key"]
    assert cols["unit_price"]["type"] == "numeric(10,2)"
    assert {"column": "order_id", "references": "orders(order_id)"} in info["foreign_keys"]
    assert len(info["sample_rows"]) == 3
    assert pgdb.describe_table("orders; DROP TABLE orders")["ok"] is False


def test_results_are_json_friendly_and_capped(pgdb):
    out = pgdb.run_sql("SELECT order_date, unit_price FROM orders JOIN order_items "
                       "USING (order_id) ORDER BY order_item_id", limit=5)
    assert out["ok"] and out["truncated"] and len(out["rows"]) == 5
    date, price = out["rows"][0]
    assert isinstance(date, str) and isinstance(price, float)


def test_percent_signs_stay_literal(pgdb):
    assert pgdb.run_sql("SELECT 'a%b' AS x, '%s' AS y")["rows"] == [["a%b", "%s"]]


def test_slow_queries_time_out(pgdb):
    out = pgdb.run_sql("SELECT COUNT(*) FROM generate_series(1, 1e10)", timeout_s=0.5)
    assert out == {"ok": False, "error": "Query timed out after 0.5 seconds."}


def test_parse_guard_runs_first(pgdb):
    assert "not allowed" in pgdb.run_sql("SELECT pg_sleep(5)")["error"]
    assert "SELECT or WITH" in pgdb.run_sql("DROP TABLE orders")["error"]


@pytest.mark.parametrize("statement", [
    "DELETE FROM orders",
    "INSERT INTO orders VALUES (99999, 1, '2024-01-01', 'x')",
    "UPDATE products SET unit_price = 0",
    "CREATE TABLE shop.evil (x int)",
    "DROP TABLE orders",
    "SELECT 1; DELETE FROM orders",
])
def test_database_refuses_writes_even_past_the_parser(pgdb, statement):
    """Skip layer 1 on purpose: the role and the READ ONLY transaction still say no."""
    out = pgdb._query(statement, (), limit=10, timeout_s=2)
    assert out["ok"] is False
    assert pgdb.run_sql("SELECT COUNT(*) FROM orders")["rows"] == [[2500]]


def test_sql_role_cannot_read_other_schemas(pgdb):
    out = pgdb._query("SELECT COUNT(*) FROM rag.chunks", (), limit=1, timeout_s=2)
    assert out["ok"] is False and "permission denied" in out["error"]


# ------------------------------------------------------------------ retrieval


@pytest.mark.parametrize(("query", "expected_source"), [
    ("What is a VIP customer?", "kpi_definitions.md"),
    ("free shipping threshold", "shipping_policy.md"),
    ("when is the holiday season", "promotions.md"),
    ("how long do refunds take", "returns_policy.md"),
])
def test_hybrid_search_finds_the_right_document(store, query, expected_source):
    hits = store.search(query)
    assert hits and hits[0]["source"] == expected_source
    assert {"id", "text", "score", "similarity", "heading"} <= set(hits[0])
    assert hits[0]["id"].startswith(expected_source + "#")


def test_unknown_words_give_weak_matches(store):
    hits = store.search("qwxz zzzq")
    assert all(h["similarity"] < 0.3 for h in hits)
    assert store.search("   ") == []


def test_ingest_skips_unchanged_files(pg):
    import psycopg

    from analyst_agent.rag import HashEmbedder, ingest

    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        stats = ingest(conn, [DOCS_DIR], HashEmbedder())
    assert stats["files"] == 0 and stats["skipped"] == len(list(DOCS_DIR.glob("*.md")))


def test_store_refuses_another_embedding_model(pg):
    from analyst_agent.rag import HashEmbedder, PgVectorStore

    other = HashEmbedder()
    other.model = "other-model"
    with pytest.raises(ValueError, match="embedded with"):
        PgVectorStore(pg["rag"], other)


def test_rag_role_cannot_read_business_data(pg):
    import psycopg

    with psycopg.connect(pg["rag"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("SELECT COUNT(*) FROM shop.orders")


# ------------------------------------------------------------------ the graph on Postgres


def run_graph(pgdb, store, llms, question, limits=None):
    async def go():
        async with MCPTools.in_process(pgdb, store) as tools:
            return await GraphAgent(llms, tools, limits=limits).arun(question)

    return asyncio.run(go())


def test_sql_question_runs_on_postgres_and_cites_a_definition(pgdb, store):
    sql = ("SELECT COUNT(*) FROM (SELECT o.customer_id FROM orders o JOIN order_items oi "
           "USING (order_id) WHERE o.status <> 'cancelled' GROUP BY o.customer_id "
           "HAVING SUM(oi.quantity * oi.unit_price) >= 5000) AS vip")
    writer = FakeLLM([tool_turn(("write_sql", {"sql": sql, "tables_used": ["orders"]}))])
    llms = {
        "router": FakeLLM([tool_turn(("route", {"route": "sql"}))]),
        "sql_writer": writer,
        "explainer": FakeLLM([tool_turn(("final_answer", {
            "answer": "59 VIP customers.",
            "citations": ["kpi_definitions.md#3", "made_up.md#9"],
        }))]),
        "rewriter": FakeLLM([tool_turn(("search_query", {"query": "VIP customer"}))]),
    }
    result = run_graph(pgdb, store, llms, "How many VIP customers do we have?")
    assert result.status == "ok", result.error
    assert result.answer.citations == ["kpi_definitions.md#3"]  # the made-up id is dropped
    prompt = writer.calls[0][0]["content"] + writer.calls[0][1]["content"]
    assert "PostgreSQL" in prompt and "[kpi_definitions.md#3]" in prompt
    assert result.answer.sql == sql and pgdb.run_sql(sql)["rows"] == [[59]]


def test_docs_question_is_answered_from_documents_with_citations(pgdb, store):
    llms = {
        "router": FakeLLM([tool_turn(("route", {"route": "docs"}))]),
        "sql_writer": FakeLLM([]),
        "explainer": FakeLLM([tool_turn(("final_answer", {
            "answer": "Refunds take up to 5 working days.",
            "citations": ["returns_policy.md#1"],
        }))]),
    }
    result = run_graph(pgdb, store, llms, "How long do refunds take?")
    assert result.status == "ok" and result.answer.sql == ""
    assert result.answer.citations == ["returns_policy.md#1"]
    assert [c["name"] for c in result.tool_calls] == ["search_docs"]


def test_weak_retrieval_rewrites_the_query_once(pgdb, store):
    rewriter = FakeLLM([tool_turn(("search_query", {"query": "Iberia region Spain Portugal"}))])
    llms = {
        "router": FakeLLM([tool_turn(("route", {"route": "docs"}))]),
        "sql_writer": FakeLLM([]),
        "explainer": FakeLLM([tool_turn(("final_answer", {
            "answer": "Iberia is Spain and Portugal.", "citations": ["sales_regions.md#1"],
        }))]),
        "rewriter": rewriter,
    }
    limits = GraphLimits(min_doc_similarity=0.99)  # force the first search to count as weak
    result = run_graph(pgdb, store, llms, "Which countries are in Iberia?", limits)
    assert len(rewriter.calls) == 1
    queries = [c["arguments"]["query"] for c in result.tool_calls if c["name"] == "search_docs"]
    assert queries == ["Which countries are in Iberia?", "Iberia region Spain Portugal"]
    assert result.answer.citations == ["sales_regions.md#1"]


def test_an_answer_without_real_citations_is_replaced(pgdb, store):
    llms = {
        "router": FakeLLM([tool_turn(("route", {"route": "docs"}))]),
        "sql_writer": FakeLLM([]),
        "explainer": FakeLLM([tool_turn(("final_answer", {
            "answer": "We offer a lifetime warranty.", "citations": ["warranty.md#0"],
        }))]),
    }
    result = run_graph(pgdb, store, llms, "Do you offer a warranty on refunds?")
    assert result.answer.answer == NOT_IN_DOCS_ANSWER and result.answer.citations == []


def test_an_expensive_query_waits_for_approval(pgdb, store):
    """The planner's estimate decides, before anything runs."""
    from langgraph.checkpoint.memory import InMemorySaver

    from analyst_agent.policy import Policy, Role

    big = "SELECT COUNT(*) FROM order_items a CROSS JOIN order_items b"
    llms = {
        "router": FakeLLM([tool_turn(("route", {"route": "sql"}))]),
        "sql_writer": FakeLLM([tool_turn(("write_sql", {"sql": big, "tables_used": []}))]),
        "explainer": FakeLLM([]),
    }
    assert pgdb.estimate(big)["cost"] > 1000 > pgdb.estimate("SELECT 1")["cost"]

    async def go():
        async with MCPTools.in_process(pgdb, store) as tools:
            policy = Policy({"clerk": Role("clerk", approval_cost=1000)})
            agent = GraphAgent(llms, tools, checkpointer=InMemorySaver(), policy=policy)
            return await agent.arun("How many pairs?", role="clerk", thread_id="t")

    result = asyncio.run(go())
    assert result.status == "needs_approval" and result.rows == []
    ran = [c["arguments"]["sql"] for c in result.tool_calls if c["name"] == "run_sql"]
    assert all(sql.endswith("LIMIT 0") for sql in ran)  # only the check, which reads no row
