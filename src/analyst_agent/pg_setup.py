"""Set up the Postgres side of the app: read-only roles, the demo shop data, the docs store.

    python -m analyst_agent.pg_setup roles    # schemas shop + rag, roles analyst_sql + analyst_rag
    python -m analyst_agent.pg_setup demo     # copy data/demo.db into the shop schema
    python -m analyst_agent.pg_setup docs     # chunk + embed + store data/docs/*.md (pgvector)
    python -m analyst_agent.pg_setup rows     # row-level security from the access rules (--rules)
    python -m analyst_agent.pg_setup all      # demo data with its row rules, docs

It connects with the admin URL (DATABASE_URL, or --admin-url). The agent itself never uses
that URL: it reads data through SQL_DATABASE_URL (role analyst_sql) and documents through
RAG_DATABASE_URL (role analyst_rag), and both roles can only SELECT from their own schema.

Role passwords come from SQL_READER_PASSWORD and RAG_READER_PASSWORD. Without them, local-only
defaults are used and a warning is printed. The same goes for ROW_SCOPE_KEY, which signs the rows
a question may see (access.py): the agent and the database need the same key.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from dotenv import load_dotenv

from analyst_agent.access import LOCAL_KEY, Rules, install_row_rules

ROOT = Path(__file__).resolve().parents[2]
DEMO_DB = ROOT / "data" / "demo.db"
DOCS_DIR = ROOT / "data" / "docs"
DEMO_RULES = ROOT / "data" / "access_rules.json"

SQL_ROLE = "analyst_sql"
RAG_ROLE = "analyst_rag"
LOCAL_PASSWORDS = {SQL_ROLE: "analyst-sql-local-only", RAG_ROLE: "analyst-rag-local-only"}

# Typed copy of the SQLite demo schema: real dates and exact money.
DEMO_SCHEMA = """
CREATE TABLE shop.customers (
    customer_id  integer PRIMARY KEY,
    name         text NOT NULL,
    email        text NOT NULL,
    country      text NOT NULL,
    signup_date  date NOT NULL
);
CREATE TABLE shop.products (
    product_id  integer PRIMARY KEY,
    name        text NOT NULL,
    category    text NOT NULL,
    unit_price  numeric(10, 2) NOT NULL
);
CREATE TABLE shop.orders (
    order_id     integer PRIMARY KEY,
    customer_id  integer NOT NULL REFERENCES shop.customers(customer_id),
    order_date   date NOT NULL,
    status       text NOT NULL
);
CREATE TABLE shop.order_items (
    order_item_id  integer PRIMARY KEY,
    order_id       integer NOT NULL REFERENCES shop.orders(order_id),
    product_id     integer NOT NULL REFERENCES shop.products(product_id),
    quantity       integer NOT NULL,
    unit_price     numeric(10, 2) NOT NULL
);
CREATE INDEX ON shop.orders (customer_id);
CREATE INDEX ON shop.orders (order_date);
CREATE INDEX ON shop.order_items (order_id);
CREATE INDEX ON shop.order_items (product_id);
"""
DEMO_TABLES = ("customers", "products", "orders", "order_items")


def role_password(role: str) -> str:
    env = "SQL_READER_PASSWORD" if role == SQL_ROLE else "RAG_READER_PASSWORD"
    value = os.getenv(env)
    if not value:
        print(f"warning: {env} is not set, using a local-only default password", file=sys.stderr)
        return LOCAL_PASSWORDS[role]
    return value


def role_url(admin_url: str, role: str, password: str) -> str:
    """The admin URL with another user and password (same host, port and database)."""
    parts = urlsplit(admin_url)
    host = parts.hostname or "localhost"
    netloc = f"{quote(role)}:{quote(password, safe='')}@{host}"
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def setup_roles(conn) -> None:
    """Schemas and the two SELECT-only login roles. Safe to run again (rotates passwords)."""
    from psycopg import sql

    database = conn.execute("SELECT current_database()").fetchone()[0]
    conn.execute("CREATE SCHEMA IF NOT EXISTS shop")
    conn.execute("CREATE SCHEMA IF NOT EXISTS rag")
    for role, schema in ((SQL_ROLE, "shop"), (RAG_ROLE, "rag")):
        exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
        ident = sql.Identifier(role)
        password = sql.Literal(role_password(role))
        verb = "ALTER" if exists else "CREATE"
        conn.execute(sql.SQL(verb + " ROLE {} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE "
                             "NOINHERIT NOREPLICATION CONNECTION LIMIT 20 PASSWORD {}")
                     .format(ident, password))
        if conn.execute("SELECT rolbypassrls FROM pg_roles WHERE rolname = %s",
                        (role,)).fetchone()[0]:
            raise RuntimeError(f"{role} has BYPASSRLS: row-level access would not apply to it.")
        schema_id = sql.Identifier(schema)
        conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}")
                     .format(sql.Identifier(database), ident))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(schema_id, ident))
        conn.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA {} TO {}")
                     .format(schema_id, ident))
        conn.execute(sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA {} GRANT SELECT ON TABLES TO {}")
                     .format(schema_id, ident))
        conn.execute(sql.SQL("REVOKE CREATE ON SCHEMA public FROM {}").format(ident))
        # Role defaults: a second line of defence if a session forgets its own settings.
        conn.execute(sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on")
                     .format(ident))
        conn.execute(sql.SQL("ALTER ROLE {} SET statement_timeout = '15s'").format(ident))
        # rag also needs public, where the vector type and its operators live
        path = [schema_id, sql.Identifier("public")] if schema == "rag" else [schema_id]
        conn.execute(sql.SQL("ALTER ROLE {} SET search_path = {}")
                     .format(ident, sql.SQL(", ").join(path)))


def load_demo(conn, sqlite_path: Path = DEMO_DB) -> dict:
    """Replace the shop schema's demo tables with the rows of the SQLite demo database."""
    src = sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True)
    counts = {}
    try:
        with conn.transaction():
            for table in reversed(DEMO_TABLES):
                conn.execute(f"DROP TABLE IF EXISTS shop.{table} CASCADE")
            conn.execute(DEMO_SCHEMA)
            for table in DEMO_TABLES:
                rows = src.execute(f"SELECT * FROM {table}").fetchall()
                with conn.cursor().copy(f"COPY shop.{table} FROM STDIN") as copy:
                    for row in rows:
                        copy.write_row(row)
                counts[table] = len(rows)
            conn.execute("ANALYZE shop.customers, shop.products, shop.orders, shop.order_items")
    finally:
        src.close()
    grant_readers(conn)
    load_rules(conn, DEMO_RULES)  # the tables are new, so their row rules are gone
    return counts


def load_rules(conn, path: Path, schema: str = "shop") -> list[str]:
    """Install the row rules of a file. Returns the tables that are now protected."""
    key = os.getenv("ROW_SCOPE_KEY")
    if not key:
        print("warning: ROW_SCOPE_KEY is not set, using a local-only default key", file=sys.stderr)
    return install_row_rules(conn, Rules.load(path), schema, SQL_ROLE, key or LOCAL_KEY)


def grant_readers(conn) -> None:
    """(Re)grant each reader its schema. Needed after a table or schema was re-created."""
    for role, schema in ((SQL_ROLE, "shop"), (RAG_ROLE, "rag")):
        conn.execute(f"GRANT USAGE ON SCHEMA {schema} TO {role}")
        conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO {role}")


def load_docs(conn, docs_dir: Path = DOCS_DIR, rebuild: bool = False) -> dict:
    from analyst_agent.rag import embedder_from_env, ingest

    embedder = embedder_from_env()
    stats = ingest(conn, [docs_dir], embedder, rebuild=rebuild)
    grant_readers(conn)
    return stats | {"model": embedder.model, "dim": embedder.dim}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="pg_setup", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["roles", "demo", "docs", "rows", "all"])
    parser.add_argument("--admin-url", default=None, help="default: DATABASE_URL")
    parser.add_argument("--sqlite", type=Path, default=DEMO_DB, help="demo source for 'demo'")
    parser.add_argument("--docs", type=Path, default=DOCS_DIR, help="markdown folder for 'docs'")
    parser.add_argument("--rules", type=Path, default=DEMO_RULES, help="access rules for 'rows'")
    parser.add_argument("--schema", default="shop", help="schema of the tables in the rules")
    parser.add_argument("--rebuild", action="store_true", help="drop the rag store first")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import psycopg

    load_dotenv(ROOT / ".env")
    args = parse_args(argv)
    admin_url = args.admin_url or os.getenv("DATABASE_URL")
    if not admin_url:
        print("pg_setup: set DATABASE_URL or pass --admin-url", file=sys.stderr)
        return 2
    with psycopg.connect(admin_url, autocommit=True) as conn:
        if args.command in ("roles", "all"):
            setup_roles(conn)
            print(f"roles: {SQL_ROLE} (shop, SELECT only), {RAG_ROLE} (rag, SELECT only)")
        if args.command in ("demo", "all"):
            print(f"demo: {load_demo(conn, args.sqlite)}")
        if args.command == "rows":
            print(f"rows: {', '.join(load_rules(conn, args.rules, args.schema))} protected")
        if args.command in ("docs", "all"):
            print(f"docs: {load_docs(conn, args.docs, rebuild=args.rebuild)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
