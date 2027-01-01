"""Read-only Postgres access for model-written SQL, with the same contract as db.Database.

The SQL that runs here is written by a language model, so no single check is trusted on its
own. Six layers stand between a query and the data:

1. Parse check (sqlglot, Postgres dialect): exactly one statement, and it must be a query
   (SELECT / WITH / UNION ...). Anything that writes, locks (FOR UPDATE), creates a table
   (SELECT INTO), calls a dangerous function (pg_sleep, pg_read_file, dblink, set_config...)
   or names a table outside the data schema is rejected before it reaches the server.
2. A login role that only has USAGE + SELECT on the data schema (see ``pg_setup.py``).
3. Every query runs inside ``BEGIN READ ONLY`` and is always rolled back.
4. ``statement_timeout``, ``lock_timeout`` and a row cap stop runaway queries.
5. ``search_path`` is pinned to the data schema for the transaction, so an unqualified name
   can only mean a table there.
6. Row-level security on the tables that have rules (access.py). Each transaction carries the
   signed scope of the person who asks. The model's SQL is sent as one prepared statement, so it
   cannot bring a second one along that changes the scope.

``run_sql`` never raises for bad SQL: it returns ``{"ok": False, "error": ...}`` so the agent
can show the error to the model and let it repair the query.
"""

from __future__ import annotations

import atexit
import datetime as dt
import logging
import os
import uuid
from decimal import Decimal

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from analyst_agent.access import SETTING, Scope, scope_key, sign_scope
from analyst_agent.db import DEFAULT_ROW_LIMIT, DEFAULT_TIMEOUT_S, SqlRejected

DEFAULT_SCHEMA = "shop"

# sqlglot logs a warning for syntax it hands back as a raw Command; we reject those anyway.
logging.getLogger("sqlglot").setLevel(logging.ERROR)

# Functions a read-only analyst query never needs. Some only waste time (pg_sleep), the rest
# read files, reach other servers, change settings or take locks.
BLOCKED_FUNCTIONS = {
    "pg_sleep", "pg_sleep_for", "pg_sleep_until",
    "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file", "pg_ls_logdir",
    "pg_ls_waldir", "pg_ls_tmpdir", "pg_ls_archive_statusdir",
    "lo_import", "lo_export", "lo_get", "lo_open", "lo_create", "lo_unlink", "lo_put",
    "dblink", "dblink_exec", "dblink_connect", "dblink_send_query",
    "set_config", "current_setting",
    "pg_terminate_backend", "pg_cancel_backend", "pg_reload_conf", "pg_rotate_logfile",
    "pg_advisory_lock", "pg_advisory_xact_lock", "pg_try_advisory_lock",
    "pg_advisory_lock_shared", "pg_try_advisory_xact_lock",
    "nextval", "setval", "query_to_xml", "query_to_xml_and_xmlschema", "table_to_xml",
    "database_to_xml", "schema_to_xml", "cursor_to_xml", "txid_current", "pg_current_xact_id",
    "pg_notify", "pg_logical_emit_message",
}
# Whole families of server functions: none of them belong in a business question.
BLOCKED_PREFIXES = ("pg_", "lo_", "dblink", "txid_")
# Schemas a query may never name, even if the role could read them.
BLOCKED_SCHEMAS = {"pg_catalog", "information_schema", "pg_toast"}

_WRITE_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
    exp.Command, exp.Into, exp.Lock, exp.Copy, exp.TruncateTable, exp.Set, exp.Use,
)


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return node.name.lower()  # the bare name, also for a quoted "pg_sleep"(1)
    return node.sql_name().lower()


def check_postgres_sql(sql: str, schema: str = DEFAULT_SCHEMA) -> str:
    """Return the statement without a trailing ';', or raise SqlRejected with a reason the
    model can act on."""
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        raise SqlRejected("Empty SQL statement.")
    try:
        statements = [s for s in sqlglot.parse(text, read="postgres") if s is not None]
    except ParseError as exc:
        first = str(exc).splitlines()[0]
        raise SqlRejected(f"Could not parse the SQL: {first}") from None
    if len(statements) != 1:
        raise SqlRejected("Only one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise SqlRejected(
            f"Only SELECT or WITH queries are allowed, got {tree.key.upper()}."
        )

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for node in tree.walk():
        if isinstance(node, _WRITE_NODES):
            raise SqlRejected(f"{node.key.upper()} is not allowed in a read-only query.")
        if isinstance(node, exp.Func):
            name = _function_name(node)
            if name in BLOCKED_FUNCTIONS or name.startswith(BLOCKED_PREFIXES):
                raise SqlRejected(f"The function {name}() is not allowed.")
        if isinstance(node, exp.Table) and isinstance(node.this, exp.Identifier):
            table_schema = (node.db or "").lower()
            if node.catalog:
                raise SqlRejected("Cross-database names are not allowed.")
            if table_schema in BLOCKED_SCHEMAS or table_schema.startswith("pg_"):
                raise SqlRejected("System catalogs are not available. Use list_tables.")
            if table_schema and table_schema != schema.lower():
                raise SqlRejected(f"Only tables of the {schema!r} schema can be queried.")
            if not table_schema and node.name.lower().startswith("pg_") and (
                node.name.lower() not in cte_names
            ):
                raise SqlRejected("System catalogs are not available. Use list_tables.")
    return text


def to_json_value(value):
    """Turn Postgres values into what the model and the scorer can compare."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return str(value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, memoryview):
        return bytes(value)
    return value


class PostgresDatabase:
    """A Postgres schema that can only be read. Connect with a SELECT-only role."""

    dialect = "postgres"
    shared_tables: frozenset[str] = frozenset()  # set from the access rules by the MCP server

    def __init__(
        self,
        url: str,
        schema: str = DEFAULT_SCHEMA,
        *,
        pool_size: int = 4,
        connect_timeout_s: float = 10.0,
        row_key: str | None = None,
    ):
        from psycopg_pool import ConnectionPool

        if not url.startswith(("postgresql://", "postgres://")):
            raise ValueError("PostgresDatabase needs a postgresql:// URL.")
        self.url = url
        self.schema = schema
        self._row_key = row_key or scope_key()
        self.pool = ConnectionPool(
            conninfo=url,
            min_size=1,
            max_size=pool_size,
            kwargs={"connect_timeout": int(connect_timeout_s), "application_name": "analyst-sql"},
            open=False,
        )
        self.pool.open(wait=True, timeout=connect_timeout_s)
        atexit.register(self.close)  # pool threads must stop before the interpreter does

    def close(self) -> None:
        self.pool.close()

    def __repr__(self) -> str:  # never print the URL: it may hold a password
        return f"PostgresDatabase(schema={self.schema!r})"

    # ------------------------------------------------------------------ core
    def _read_only(self, conn, timeout_s: float, scope: Scope) -> None:
        from psycopg import sql

        conn.execute("SET TRANSACTION READ ONLY")
        conn.execute(f"SET LOCAL statement_timeout = {max(int(timeout_s * 1000), 1)}")
        conn.execute("SET LOCAL lock_timeout = 1000")
        conn.execute("SET LOCAL idle_in_transaction_session_timeout = 30000")
        conn.execute(sql.SQL("SET LOCAL search_path = {}").format(sql.Identifier(self.schema)))
        conn.execute(sql.SQL("SET LOCAL {} = {}").format(
            sql.Identifier(*SETTING.split(".")), sql.Literal(sign_scope(scope, self._row_key))))

    def _query(self, statement, params=None, *, limit: int, timeout_s: float,
               scope: Scope | None = None, one_statement: bool = False) -> dict:
        """Run trusted or checked SQL in a read-only transaction that is always rolled back."""
        import psycopg

        try:
            with self.pool.connection() as conn:
                try:
                    with conn.cursor() as cur:
                        self._read_only(conn, timeout_s, scope or {})
                        cur.execute(statement, params, prepare=one_statement or None)
                        columns = [d.name for d in cur.description or []]
                        fetched = cur.fetchmany(limit + 1) if cur.description else []
                finally:
                    conn.rollback()
        except psycopg.errors.QueryCanceled:
            return {"ok": False, "error": f"Query timed out after {timeout_s:g} seconds."}
        except psycopg.errors.InsufficientPrivilege:
            return {"ok": False, "error": "SQL error: permission denied (read-only access)."}
        except psycopg.Error as exc:
            diag = getattr(exc, "diag", None)
            message = (diag.message_primary if diag else None) or str(exc).splitlines()[0]
            hint = diag.message_hint if diag else None
            return {"ok": False, "error": f"SQL error: {message}" + (f" ({hint})" if hint else "")}
        truncated = len(fetched) > limit
        rows = [[to_json_value(v) for v in row] for row in fetched[:limit]]
        return {"ok": True, "columns": columns, "rows": rows, "truncated": truncated}

    def run_sql(
        self,
        sql: str,
        limit: int = DEFAULT_ROW_LIMIT,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        scope: Scope | None = None,
    ) -> dict:
        """Run one model-written query. Same result shape as ``Database.run_sql``. `scope` limits
        the rows, for example ``{"country": ("France",)}``; None or empty: every row."""
        try:
            cleaned = check_postgres_sql(sql, self.schema)
        except SqlRejected as exc:
            return {"ok": False, "error": str(exc)}
        if scope and (problem := self._unprotected(cleaned)):
            return {"ok": False, "error": problem}
        # psycopg would read a '%' as a placeholder without params; this keeps it literal.
        return self._query(cleaned.replace("%", "%%"), (), limit=limit, timeout_s=timeout_s,
                           scope=scope, one_statement=True)

    def estimate(self, sql: str, scope: Scope | None = None) -> dict:
        """The planner's estimate for one model-written query, without running it.

        ``{"ok": True, "cost": float, "rows": int}``. The cost has no unit; it is good for
        comparing a query with a limit (policy.py), not for predicting seconds."""
        try:
            cleaned = check_postgres_sql(sql, self.schema)
        except SqlRejected as exc:
            return {"ok": False, "error": str(exc)}
        plan = self._query("EXPLAIN (FORMAT JSON) " + cleaned.replace("%", "%%"), (),
                           limit=1, timeout_s=DEFAULT_TIMEOUT_S, scope=scope,
                           one_statement=True)
        if not plan["ok"]:
            return plan
        top = plan["rows"][0][0][0]["Plan"]
        return {"ok": True, "cost": float(top["Total Cost"]), "rows": int(top["Plan Rows"])}

    def _unprotected(self, sql: str) -> str | None:
        """Why a limited person cannot read this yet: a table or view without row security.

        The rules file says what should be protected; this asks the database what is. Which of
        these tables are meant for everybody is policy.py's decision, through `shared`."""
        names = [t.name for t in sqlglot.parse_one(sql, read="postgres").find_all(exp.Table)]
        found = self._query(
            "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = %s AND c.relname = ANY (%s) AND NOT c.relrowsecurity "
            "AND NOT c.relname = ANY (%s) LIMIT 1",
            (self.schema, names, sorted(self.shared_tables)), limit=1,
            timeout_s=DEFAULT_TIMEOUT_S,
        )
        if not found["ok"]:
            return found["error"]
        if found["rows"]:
            return f"{found['rows'][0][0]!r} has no row-level security yet (pg_setup rows)."
        return None

    # ------------------------------------------------- schema helpers (trusted code)
    def list_tables(self) -> list[str]:
        result = self._query(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = %s AND table_type IN ('BASE TABLE', 'VIEW') "
            "ORDER BY table_name",
            (self.schema,), limit=10_000, timeout_s=DEFAULT_TIMEOUT_S,
        )
        if not result["ok"]:
            raise ConnectionError(result["error"])
        return [r[0] for r in result["rows"]]

    def describe_table(self, table: str, scope: Scope | None = None) -> dict:
        """Columns, primary key, foreign keys and 3 sample rows of one table."""
        from psycopg import sql

        if table not in self.list_tables():  # also blocks injection through the name
            return {"ok": False, "error": f"Unknown table: {table!r}"}
        cols = self._query(
            "SELECT a.attname, format_type(a.atttypid, a.atttypmod), "
            "  COALESCE(a.attnum = ANY (i.indkey), false) "
            "FROM pg_attribute a "
            "JOIN pg_class c ON c.oid = a.attrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "LEFT JOIN pg_index i ON i.indrelid = c.oid AND i.indisprimary "
            "WHERE n.nspname = %s AND c.relname = %s AND a.attnum > 0 AND NOT a.attisdropped "
            "ORDER BY a.attnum",
            (self.schema, table), limit=1000, timeout_s=DEFAULT_TIMEOUT_S,
        )
        fks = self._query(
            "SELECT a.attname, cf.relname, af.attname "
            "FROM pg_constraint con "
            "JOIN pg_class c ON c.oid = con.conrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "JOIN pg_class cf ON cf.oid = con.confrelid "
            "CROSS JOIN LATERAL unnest(con.conkey, con.confkey) AS k(src, dst) "
            "JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.src "
            "JOIN pg_attribute af ON af.attrelid = con.confrelid AND af.attnum = k.dst "
            "WHERE con.contype = 'f' AND n.nspname = %s AND c.relname = %s",
            (self.schema, table), limit=1000, timeout_s=DEFAULT_TIMEOUT_S,
        )
        sample = self._query(
            sql.SQL("SELECT * FROM {}.{} LIMIT 3").format(
                sql.Identifier(self.schema), sql.Identifier(table)
            ),
            limit=3, timeout_s=DEFAULT_TIMEOUT_S, scope=scope,
        ) if not scope or not self._unprotected(f'SELECT * FROM "{table}"') else {
            "ok": True, "rows": []}
        for part in (cols, fks, sample):
            if not part["ok"]:
                return part
        return {
            "ok": True,
            "table": table,
            "columns": [
                {"name": name, "type": dtype, "primary_key": bool(pk)}
                for name, dtype, pk in cols["rows"]
            ],
            "foreign_keys": [
                {"column": col, "references": f"{ref_table}({ref_col})"}
                for col, ref_table, ref_col in fks["rows"]
            ],
            "sample_rows": sample["rows"],
        }


def open_database(target: str, schema: str | None = None):
    """A SQLite file path or a postgresql:// URL -> a read-only database object.
    The Postgres schema is `schema`, else SQL_SCHEMA, else the demo's."""
    target = str(target)
    if target.startswith(("postgresql://", "postgres://")):
        return PostgresDatabase(target, schema or os.getenv("SQL_SCHEMA") or DEFAULT_SCHEMA)
    from analyst_agent.db import Database

    return Database(target)
