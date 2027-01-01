"""Row-level access: which rows a role may see, enforced by Postgres itself.

Table permissions (policy.py) decide whether a role may read `orders` at all. Here a manager for
France gets the French orders and nothing else, in every query, however it is written.

Three parts:

* The **rules** file (ACCESS_RULES_PATH) says how each table is tied to a dimension such as the
  country, and which tables hold people (small_groups.py):

      {"rows": {"country": {"customers": "country",
                            "orders": "customer_id -> customers",
                            "order_items": "order_id -> orders"}},
       "shared": ["products"],
       "people": {...}}

  ``a -> b`` reads "follow my column `a` to the table `b`": the row is visible when that row is.
* ``install_row_rules`` turns them into Postgres row-level security policies. The database applies
  them to every scan, so joins, subqueries and error messages are covered without parsing them.
* The **scope** of a question, ``{"country": ["France"]}``, travels to the database in a setting
  of the transaction. A setting is something SQL can change, so it is signed: the policies check
  the signature with a key that the SELECT-only role cannot read. No signature, no rows.

This separates people inside ONE business. Two businesses get two installs (onboard.py).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import jwt

SETTING = "analyst.rows"
LOCAL_KEY = "row-scope-local-only"  # like the local role passwords of pg_setup.py
CALLER_META = "analyst-agent/caller"  # where an MCP call carries its signed caller
CALLER_SECONDS = 60
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

Scope = dict[str, tuple[str, ...]]  # dimension -> allowed values; {} means every row


class AccessError(ValueError):
    """The rules or a scope cannot be used. Never continue without them."""


# --------------------------------------------------------------------------- rules


@dataclass(frozen=True)
class Link:
    """How a table reaches a value: its own column, or a column followed to another table."""

    column: str
    table: str | None = None

    @classmethod
    def parse(cls, text: str) -> Link:
        column, arrow, table = (part.strip() for part in str(text).partition("->"))
        for name in (column, table) if arrow else (column,):
            if not _NAME.fullmatch(name):
                raise AccessError(f"Bad rule {text!r}: expected 'column' or 'column -> table'.")
        return cls(column.lower(), table.lower() if arrow else None)


def _links(section: dict, where: str) -> dict[str, Link]:
    links = {str(t).lower(): Link.parse(rule) for t, rule in section.items()}
    for table, link in links.items():
        if not _NAME.fullmatch(table):
            raise AccessError(f"{where}: {table!r} is not a table name.")
        seen, step = {table}, link
        while step.table is not None:  # every chain has to end at a real column
            if step.table in seen or step.table not in links:
                raise AccessError(f"{where}: {table!r} leads to {step.table!r}, which has no rule "
                                  "or comes back to itself.")
            seen.add(step.table)
            step = links[step.table]
    return links


@dataclass(frozen=True)
class Rules:
    rows: dict[str, dict[str, Link]] = field(default_factory=dict)  # dimension -> table -> link
    shared: frozenset[str] = frozenset()  # tables with nothing to hide, readable in every scope
    people: dict[str, Link] = field(default_factory=dict)  # table -> the person a row is about
    identifiers: frozenset[str] = frozenset()  # columns that point at one person or one event

    @classmethod
    def load(cls, path: Path) -> Rules:
        return cls.from_dict(json.loads(path.read_text("utf-8")))

    @classmethod
    def from_dict(cls, data: dict) -> Rules:
        unknown = set(data) - {"rows", "shared", "people", "identifiers"}
        if unknown:
            raise AccessError(f"Unknown sections in the access rules: {sorted(unknown)}")
        people = _links(data.get("people", {}), "people")
        subjects = {link.column for link in people.values()}
        return cls(
            {d: _links(tables, d) for d, tables in data.get("rows", {}).items()},
            frozenset(t.lower() for t in data.get("shared", [])),
            people,
            frozenset(c.lower() for c in data.get("identifiers", [])) | subjects,
        )

    @classmethod
    def from_env(cls, root: Path | None = None) -> Rules:
        path = os.getenv("ACCESS_RULES_PATH")
        if not path:
            return cls()
        target = Path(path)
        return cls.load(target if target.is_absolute() or root is None else root / target)

    def uncovered(self, table: str, scope: Scope) -> str | None:
        """The first dimension of the scope that does not say which rows of `table` it allows."""
        if table.lower() in self.shared:
            return None
        return next((d for d in scope if table.lower() not in self.rows.get(d, {})), None)


def make_scope(value) -> Scope:
    """``{"country": ["France"]}`` from JSON. Anything else is an error, never 'every row'."""
    if not isinstance(value, dict):
        raise AccessError("A row scope must be an object: {dimension: [values]}.")
    scope = {}
    for dimension, allowed in value.items():
        if isinstance(allowed, str) or not isinstance(allowed, list | tuple):
            raise AccessError(f"The allowed values of {dimension!r} must be a list.")
        scope[str(dimension)] = tuple(str(v) for v in allowed)
    return scope


def narrow(first: Scope, second: Scope) -> Scope:
    """The rows both scopes allow. A dimension in only one of them keeps that one's values."""
    both = {**first, **second}
    for dimension in first.keys() & second.keys():
        both[dimension] = tuple(v for v in first[dimension] if v in second[dimension])
    return both


# --------------------------------------------------------------- the signed setting


def scope_key() -> str:
    return os.getenv("ROW_SCOPE_KEY") or LOCAL_KEY


def sign_scope(scope: Scope, key: str) -> str:
    """The value of the setting: ``<signature>:<json>``. Hashed twice, as in HMAC, so that nobody
    can extend a scope they have seen."""
    body = json.dumps({d: list(v) for d, v in scope.items()}, sort_keys=True)
    inner = hashlib.sha256((key + body).encode()).hexdigest()
    return hashlib.sha256((key + inner).encode()).hexdigest() + ":" + body


_FUNCTIONS = """
CREATE SCHEMA IF NOT EXISTS row_access;
REVOKE ALL ON SCHEMA row_access FROM PUBLIC;
CREATE TABLE IF NOT EXISTS row_access.key (
    only_row boolean PRIMARY KEY DEFAULT true CHECK (only_row), key text NOT NULL);
REVOKE ALL ON row_access.key FROM PUBLIC;
-- The scope of this transaction, or NULL when it is missing or was not signed with the key.
CREATE OR REPLACE FUNCTION row_access.scope() RETURNS jsonb
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
    raw text := current_setting('analyst.rows', true);
    secret text;
    body text;
BEGIN
    IF raw IS NULL OR raw = '' THEN RETURN NULL; END IF;
    SELECT k.key INTO secret FROM row_access.key k;
    body := substr(raw, 66);
    IF secret IS NULL OR left(raw, 65) IS DISTINCT FROM encode(sha256(convert_to(
        secret || encode(sha256(convert_to(secret || body, 'UTF8')), 'hex'), 'UTF8')), 'hex') || ':'
    THEN RETURN NULL; END IF;
    RETURN body::jsonb;
END $$;
-- true: a valid scope that does not limit this dimension
CREATE OR REPLACE FUNCTION row_access.everything(dimension text) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS
$$ SELECT COALESCE(NOT (row_access.scope() ? dimension), false) $$;
CREATE OR REPLACE FUNCTION row_access.allowed(dimension text) RETURNS text[]
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS
$$ SELECT COALESCE(array_agg(v), '{}') FROM jsonb_array_elements_text(
       COALESCE(row_access.scope() -> dimension, '[]')) AS v $$;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA row_access FROM PUBLIC;
"""


def install_row_rules(conn, rules: Rules, schema: str, reader: str, key: str) -> list[str]:
    """Create the policies (admin connection). Safe to run again. Returns the protected tables.

    Only `reader` is limited. A business's own programs may use the same tables through other
    logins, and switching row security on would silently empty those without the second policy."""
    from psycopg import sql

    role = sql.Identifier(reader)
    with conn.transaction():
        conn.execute(_FUNCTIONS)
        conn.execute("INSERT INTO row_access.key (key) VALUES (%s) "
                     "ON CONFLICT (only_row) DO UPDATE SET key = excluded.key", (key,))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA row_access TO {}").format(role))
        conn.execute(sql.SQL("GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA row_access TO {}")
                     .format(role))
        tables = sorted({t for links in rules.rows.values() for t in links})
        for table in tables:
            name = sql.Identifier(schema, table)
            tests = [_row_test(d, links[table], schema)
                     for d, links in rules.rows.items() if table in links]
            conn.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(name))
            for policy in ("analyst_rows", "analyst_others"):
                conn.execute(sql.SQL("DROP POLICY IF EXISTS {} ON {}")
                             .format(sql.Identifier(policy), name))
            conn.execute(sql.SQL("CREATE POLICY analyst_rows ON {} FOR SELECT TO {} USING ({})")
                         .format(name, role, sql.SQL(" AND ").join(tests)))
            conn.execute(sql.SQL(
                "CREATE POLICY analyst_others ON {0} FOR ALL TO PUBLIC "
                "USING (current_user <> {1}) WITH CHECK (current_user <> {1})"
            ).format(name, sql.Literal(reader)))
    return tables


def _row_test(dimension: str, link: Link, schema: str):
    """The condition for one dimension. The functions sit in subqueries so that Postgres calls
    them once per query and can still use an index on the column."""
    from psycopg import sql

    everything = sql.SQL("(SELECT row_access.everything({}))").format(sql.Literal(dimension))
    column = sql.Identifier(link.column)
    if link.table is None:
        test = sql.SQL("{}::text = ANY ((SELECT row_access.allowed({}))::text[])").format(
            column, sql.Literal(dimension))
    else:  # the policies of the other table decide which of its rows this finds
        test = sql.SQL("{0} IN (SELECT {0} FROM {1})").format(
            column, sql.Identifier(schema, link.table))
    return sql.SQL("({} OR {})").format(everything, test)


# ------------------------------------------------------------- who calls the MCP server


@dataclass(frozen=True)
class Caller:
    """Who a tool call is for. The API signs it; a model never sees it and cannot write it."""

    role: str
    rows: Scope = field(default_factory=dict)
    min_group_size: int = 0

    @property
    def limited(self) -> bool:
        return bool(self.rows or self.min_group_size)

    def sign(self, key: str) -> str:
        claims = {"role": self.role, "rows": {d: list(v) for d, v in self.rows.items()},
                  "min_group_size": self.min_group_size, "exp": int(time.time()) + CALLER_SECONDS,
                  "aud": CALLER_META}
        return jwt.encode(claims, key, algorithm="HS256")

    @classmethod
    def verify(cls, token: str, key: str) -> Caller:
        try:
            claims = jwt.decode(token, key, algorithms=["HS256"], audience=CALLER_META,
                                options={"require": ["exp", "role", "rows", "min_group_size"]})
        except jwt.PyJWTError:
            raise AccessError("The caller of this tool could not be verified.") from None
        return cls(claims["role"], make_scope(claims["rows"]), int(claims["min_group_size"]))
