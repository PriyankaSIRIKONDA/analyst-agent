"""Read-only MCP server that exposes the agent's own tools to any MCP client.

It wraps a single ToolBox, so every guardrail of db.py (SELECT/WITH only, mode=ro, SQLite
authorizer, row limit, timeout) and every output bound of tools.py (50 rows, 300-char cells)
applies exactly as it does for the agent. The server adds no SQL path of its own, does not
expose final_answer and does not run the LLM agent.

Run with:  python -m analyst_agent.mcp_server            (stdio, for desktop clients)
           python -m analyst_agent.mcp_server --transport http --port 8765

The database is a SQLite file (``--db data/demo.db``) or Postgres: set SQL_DATABASE_URL to a
URL of the SELECT-only role (see pg_setup.py), and the server uses pg_db.PostgresDatabase.
The URL is read from the environment, never from the command line, so the password does not
show up in the process list. ``--docs-store pgvector`` searches the documents in Postgres
(RAG_DATABASE_URL, EMBED_MODEL) instead of the in-memory BM25 index.

A client of this server has one role for all its calls, `analyst` unless ``--role`` or MCP_ROLE says
otherwise: its tables, masked personal data, its rows, its minimum group size (gate.py). The API is
the exception. It signs each call with MCP_CALLER_KEY, so the rows follow the person who asks.

Stdout carries the stdio protocol, so nothing in this module prints to it; messages go to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from analyst_agent.access import CALLER_META
from analyst_agent.db import DEFAULT_TIMEOUT_S
from analyst_agent.gate import Gate
from analyst_agent.pg_db import open_database
from analyst_agent.policy import DEFAULT_ROLE, Policy
from analyst_agent.tools import MAX_CELL_CHARS, MODEL_ROW_LIMIT, DocsIndex, ToolBox, dialect_name

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "demo.db"
DEFAULT_DOCS = ROOT / "data" / "docs"

SERVER_NAME = "analyst-agent"
INSTRUCTIONS = (
    "Read-only access to one business database. Call list_tables, then describe_table for "
    "the tables you need. Use search_docs (when available) for definitions of business terms "
    "and company policies, then write one SELECT query and call run_sql."
)

# Every tool only reads from a local file: safe to retry, never changes anything.
READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


def to_result(payload: dict) -> CallToolResult:
    """Turn a ToolBox dict into an MCP result; ok=False becomes an isError result.

    The dict is sent twice: as structured content (for programs) and as JSON text (for
    clients that only show text). On failure the dict still carries the ``error`` message.
    """
    text = json.dumps(payload, ensure_ascii=False, default=str)
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=json.loads(text),
        is_error=not payload.get("ok", False),
    )


def build_server(
    db,
    docs=None,
    sql_timeout_s: float = DEFAULT_TIMEOUT_S,
    *,
    policy: Policy | None = None,
    role: str | None = None,
    caller_key: str | None = None,
) -> MCPServer:
    """Create the MCP server over one database and, optionally, one docs store.

    `db` is a SQLite path, a postgresql:// URL or an open database object. `docs` is a
    markdown file or folder (BM25 index), a store object with ``.search()``, or None.
    `policy`, `role` and `caller_key` decide what a call may do, see gate.py.
    """
    if isinstance(db, str | Path):
        db = open_database(db)
    if isinstance(docs, str | Path):
        docs = DocsIndex.from_file(docs)
    dialect = dialect_name(db)
    toolbox = ToolBox(db, docs, sql_timeout_s=sql_timeout_s)
    gate = Gate(toolbox, policy or Policy(), role, caller_key)

    def run(name: str, arguments: dict, ctx: Context) -> CallToolResult:
        meta = ctx.request_context.meta or {}
        return to_result(gate.call(name, arguments, meta.get(CALLER_META)))

    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.tool(
        name="list_tables",
        title="List tables",
        description=(
            "List the names of all tables in the database. Call this first to see what data "
            "exists. Returns {ok, tables: [name, ...]}."
        ),
        annotations=READ_ONLY,
    )
    def list_tables(ctx: Context) -> CallToolResult:
        return run("list_tables", {}, ctx)

    @server.tool(
        name="describe_table",
        title="Describe a table",
        description=(
            "Show the columns (name, type, primary key), foreign keys and 3 sample rows of one "
            f"table. Cells longer than {MAX_CELL_CHARS} characters are cut. Use the exact name "
            "from list_tables; an unknown name returns an error."
        ),
        annotations=READ_ONLY,
    )
    def describe_table(table: str, ctx: Context) -> CallToolResult:
        return run("describe_table", {"table": table}, ctx)

    @server.tool(
        name="run_sql",
        title="Run a read-only SQL query",
        description=(
            f"Run ONE read-only {dialect} query (SELECT or WITH only; no INSERT, UPDATE, "
            "DELETE, DROP, ATTACH, PRAGMA or several statements). Returns {ok, columns, rows, "
            f"truncated}}: at most {MODEL_ROW_LIMIT} rows are shown (truncated=true means more "
            f"exist, so aggregate or add LIMIT), cells are cut at {MAX_CELL_CHARS} characters, "
            f"and the query is stopped after {sql_timeout_s:g} seconds. A rejected or failing "
            "query returns an error message so you can fix the SQL. Check column names with "
            "describe_table first."
        ),
        annotations=READ_ONLY,
    )
    def run_sql(sql: str, ctx: Context) -> CallToolResult:
        return run("run_sql", {"sql": sql}, ctx)

    if hasattr(db, "estimate"):

        @server.tool(
            name="estimate_sql",
            title="Estimate the cost of a query",
            description=(
                "Ask the database planner what a read-only query would cost, without running it. "
                "Same rules as run_sql. Returns {ok, cost, rows}."
            ),
            annotations=READ_ONLY,
        )
        def estimate_sql(sql: str, ctx: Context) -> CallToolResult:
            return run("estimate_sql", {"sql": sql}, ctx)

    if docs is not None:
        how = (
            "Hybrid (vector + keyword) search"
            if getattr(docs, "kind", "") == "pgvector"
            else "Keyword search (BM25)"
        )

        @server.tool(
            name="search_docs",
            title="Search the business documentation",
            description=(
                f"{how} over the business documents: column meanings, KPI definitions "
                "(revenue, VIP customer, ...), regions, policies and the promotions calendar. "
                "Returns {ok, results: [{id, score, text, ...}, ...]} with the best sections; "
                "cite a section by its id. Use it BEFORE writing SQL whenever the question "
                "contains a business term."
            ),
            annotations=READ_ONLY,
        )
        def search_docs(query: str, ctx: Context) -> CallToolResult:
            return run("search_docs", {"query": query}, ctx)

    return server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="analyst-agent-mcp", description="Read-only MCP server for the analyst agent's tools."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                        help="SQLite file (default: demo). Ignored when SQL_DATABASE_URL is set.")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS,
                        help="markdown file or folder for the BM25 docs store")
    parser.add_argument("--docs-store", choices=["bm25", "pgvector"], default="bm25",
                        help="pgvector: search rag.chunks through RAG_DATABASE_URL")
    parser.add_argument("--no-docs", action="store_true", help="do not expose search_docs")
    parser.add_argument("--role", default=os.getenv("MCP_ROLE") or DEFAULT_ROLE,
                        help="what a client of this server may do (default: MCP_ROLE, else "
                        f"{DEFAULT_ROLE}). Roles: ROLES_PATH and docs/security.md")
    parser.add_argument("--sql-timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="http only")
    parser.add_argument("--port", type=int, default=8765, help="http only")
    return parser.parse_args(argv)


def open_docs(args: argparse.Namespace):
    """The docs store the flags ask for, or None. Raises ValueError with a readable reason."""
    if args.no_docs:
        return None
    if args.docs_store == "pgvector":
        from analyst_agent.rag import PgVectorStore, embedder_from_env

        url = os.getenv("RAG_DATABASE_URL")
        if not url:
            raise ValueError("--docs-store pgvector needs RAG_DATABASE_URL")
        return PgVectorStore(url, embedder_from_env())
    if not args.docs.exists():
        raise ValueError(f"docs not found: {args.docs} (use --no-docs to skip)")
    return DocsIndex.from_file(args.docs)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sql_url = os.getenv("SQL_DATABASE_URL")
    if not sql_url and not args.db.is_file():
        print(f"analyst-agent-mcp: database not found: {args.db}", file=sys.stderr)
        return 2
    try:
        docs = open_docs(args)
        db = open_database(sql_url or args.db)
        server = build_server(
            db, docs, sql_timeout_s=args.sql_timeout, policy=Policy.from_env(ROOT),
            role=args.role, caller_key=os.getenv("MCP_CALLER_KEY") or None,
        )
    except Exception as exc:  # bad URL, server down, empty store: say why and stop
        print(f"analyst-agent-mcp: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.transport == "http":
        print(
            f"analyst-agent-mcp: serving on http://{args.host}:{args.port}/mcp", file=sys.stderr
        )
        server.run("streamable-http", host=args.host, port=args.port)
    else:
        server.run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
