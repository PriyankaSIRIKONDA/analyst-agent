"""Row-level access: the signed scope, the MCP door, and the whole path through the API."""

import asyncio
import json
import os
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from analyst_agent import api
from analyst_agent.access import (
    CALLER_META,
    AccessError,
    Caller,
    Rules,
    make_scope,
    narrow,
    sign_scope,
)
from analyst_agent.graph import GraphAgent
from analyst_agent.llm import FakeLLM, tool_turn
from analyst_agent.mcp_tools import MCPTools
from analyst_agent.policy import Policy, PolicyError, Role
from analyst_agent.security import AuthError, JWTVerifier, KeyStore, RateLimiter, hash_key
from analyst_agent.store import AppStore

ROOT = Path(__file__).resolve().parents[1]
DEMO_DB = ROOT / "data" / "demo.db"
RULES = Rules.load(ROOT / "data" / "access_rules.json")
FRANCE = {"country": ("France",)}
SECRET = "a-shared-secret-of-more-than-32-characters"
ADMIN_URL = os.getenv("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(not ADMIN_URL, reason="needs TEST_DATABASE_URL")
POLICY = Policy({**Policy().roles, "france": Role("france", rows=FRANCE),
                 "marketing": Role("marketing", min_group_size=5)}, rules=RULES)


# ------------------------------------------------------------------ without a database


def test_a_scope_can_only_get_narrower():
    assert narrow({}, FRANCE) == FRANCE and narrow(FRANCE, {}) == FRANCE
    assert narrow(FRANCE, {"country": ("France", "Spain")}) == FRANCE
    assert narrow(FRANCE, {"country": ("Spain",)}) == {"country": ()}  # nothing, not everything
    assert narrow(FRANCE, {"shop": ("7",)}) == {**FRANCE, "shop": ("7",)}


@pytest.mark.parametrize("value", [None, "France", ["France"], {"country": "France"}, {"c": None}])
def test_an_unreadable_scope_is_an_error(value):
    with pytest.raises(AccessError):
        make_scope(value)


def test_the_caller_of_a_tool_is_signed():
    caller = Caller("france", FRANCE, 5)
    assert Caller.verify(caller.sign(SECRET), SECRET) == caller
    forged = jwt.encode({"role": "admin", "rows": {}, "min_group_size": 0, "aud": CALLER_META,
                         "exp": time.time() + 60}, "x" * 40, algorithm="HS256")
    unsigned = jwt.encode({"role": "admin", "rows": {}, "min_group_size": 0, "aud": CALLER_META,
                           "exp": time.time() + 60}, None, algorithm="none")
    no_rows = jwt.encode({"role": "admin", "min_group_size": 0, "aud": CALLER_META,
                          "exp": time.time() + 60}, SECRET, algorithm="HS256")
    for token in (forged, unsigned, no_rows, "", "x"):
        with pytest.raises(AccessError):
            Caller.verify(token, SECRET)


def test_a_limit_without_rules_stops_the_start():
    with pytest.raises(AccessError, match="country"):
        Policy({"france": Role("france", rows=FRANCE)})
    with pytest.raises(AccessError, match="people"):
        Policy({"marketing": Role("marketing", min_group_size=5)})


def test_the_example_roles_load(monkeypatch):
    monkeypatch.setenv("ROLES_PATH", "data/roles.example.json")
    monkeypatch.setenv("ACCESS_RULES_PATH", "data/access_rules.json")
    policy = Policy.from_env(ROOT)
    assert policy.role("iberia_analyst").rows == {"country": ("Spain", "Portugal")}
    assert policy.role("marketing").min_group_size == 5


def test_the_rows_claim_of_a_token():
    def identify(**claims):
        token = jwt.encode({"sub": "u1", "exp": time.time() + 60, **claims}, SECRET, "HS256")
        return JWTVerifier(secret=SECRET).identify(token)

    assert identify().rows == {}
    assert identify(analyst_rows={"country": ["France"]}).rows == FRANCE
    for broken in ("France", None, {"country": "France"}):
        with pytest.raises(AuthError):
            identify(analyst_rows=broken)


def serve(target, calls, role=None, caller=None, policy=POLICY):
    """Run MCP calls. `role`: another client of a server with that role. `caller`: the API."""
    from analyst_agent.mcp_server import build_server

    async def go():
        tools = (MCPTools.in_process(target, None, policy=policy) if role is None
                 else MCPTools(build_server(target, None, policy=policy, role=role)))
        async with tools:
            return [await tools.call(name, args, caller) for name, args in calls]

    return asyncio.run(go())


def sql(text):
    return ("run_sql", {"sql": text})


def test_sqlite_gives_a_limited_person_nothing():
    for kind in ({"role": "france"}, {"caller": Caller("france", FRANCE)}):
        query, table = serve(DEMO_DB, [sql("SELECT COUNT(*) FROM customers"),
                                       ("describe_table", {"table": "customers"})], **kind)
        assert "needs Postgres" in query["error"] and "needs Postgres" in table["error"]


def test_another_mcp_client_is_held_to_the_role_of_the_server():
    """What was missing before: this door showed every address to any client."""
    listed, upper, table, write = serve(DEMO_DB, [
        sql("SELECT email FROM customers LIMIT 2"), sql("SELECT UPPER(email) FROM customers"),
        ("describe_table", {"table": "customers"}), sql("DELETE FROM customers"),
    ], role="analyst")
    assert listed["rows"] == [["[hidden]"], ["[hidden]"]]
    assert "personal data" in upper["error"] and "Only SELECT" in write["error"]
    assert "@" not in json.dumps(table["sample_rows"])
    (waits,) = serve(DEMO_DB, [sql("SELECT email FROM customers LIMIT 2")], role="manager")
    assert waits["ok"] is False and "approval" in waits["error"]


def test_small_groups_are_left_out_for_both_kinds_of_caller():
    by_day = "SELECT signup_date, COUNT(*) AS n FROM customers GROUP BY signup_date"
    for kind in ({"role": "marketing"}, {"caller": Caller("marketing", {}, 5)}):
        total, days, rows, table, products = serve(DEMO_DB, [
            sql("SELECT COUNT(*) FROM customers"), sql(by_day), sql("SELECT name FROM customers"),
            ("describe_table", {"table": "customers"}), sql("SELECT COUNT(*) FROM products"),
        ], **kind)
        assert total["rows"] == [[500]] and "fewer than 5 people" in total["note"]
        assert all(n >= 5 for _, n in days["rows"])
        assert "at least 5 people" in rows["error"]
        assert table["ok"] and table["sample_rows"] == []
        assert products["rows"] == [[25]] and "note" not in products


def test_a_call_for_a_role_needs_the_shared_key():
    async def go():
        from analyst_agent.mcp_server import build_server

        async with MCPTools(build_server(DEMO_DB, role="analyst")) as tools:
            with pytest.raises(ValueError, match="MCP_CALLER_KEY"):
                await tools.call("list_tables", {}, Caller("france", FRANCE))

        server = build_server(DEMO_DB, role="analyst", caller_key=SECRET)
        async with MCPTools(server, caller_key="k" * 40) as tools:
            return await tools.call("list_tables", {}, Caller("admin"))

    assert "could not be verified" in asyncio.run(go())["error"]


def test_a_table_without_a_rule_is_refused_for_a_limited_role():
    from analyst_agent.policy import Catalog

    catalog = Catalog(frozenset({"customers", "products", "salaries"}), {})
    france = POLICY.role("france")
    POLICY.check("SELECT COUNT(*) FROM products", "postgres", france, catalog)  # shared
    with pytest.raises(PolicyError, match="salaries"):
        POLICY.check("SELECT COUNT(*) FROM salaries", "postgres", france, catalog)
    POLICY.check("SELECT COUNT(*) FROM salaries", "postgres", POLICY.role("analyst"), catalog)


# ------------------------------------------------------------------ with Postgres


@pytest.fixture(scope="module")
def shop():
    import psycopg

    from analyst_agent import pg_setup
    from analyst_agent.pg_db import PostgresDatabase

    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        pg_setup.setup_roles(conn)
        pg_setup.load_demo(conn, DEMO_DB)
        url = pg_setup.role_url(ADMIN_URL, pg_setup.SQL_ROLE,
                                pg_setup.role_password("analyst_sql"))
        db = PostgresDatabase(url)
        db.admin, db.reader_url = conn, url
        yield db
        db.close()


COUNTRIES = "SELECT country, COUNT(*) FROM customers GROUP BY country"


@needs_postgres
def test_rows_follow_the_scope(shop):
    assert shop.run_sql(COUNTRIES, scope=FRANCE)["rows"] == [["France", 251]]
    assert len(shop.run_sql(COUNTRIES)["rows"]) == 6
    assert shop.run_sql(COUNTRIES, scope={"country": ()})["rows"] == []
    assert shop.run_sql(COUNTRIES, scope={"planet": ("Mars",)})["ok"]  # not limited by country
    sample = shop.describe_table("customers", {"country": ("Spain",)})["sample_rows"]
    assert len(sample) == 3 and all("Spain" in row for row in sample)


@needs_postgres
def test_no_signature_no_rows(shop):
    """Someone with the database password, and without the key that signs the scope."""
    import psycopg

    good = sign_scope({}, "row-scope-local-only")
    values = [None, "", "{}", "0" * 64 + ":{}", sign_scope({}, "another key"),
              good + " ", good[:65] + '{"country": ["France"]}',
              sign_scope(FRANCE, "row-scope-local-only").replace("France", "Spain")]
    with psycopg.connect(shop.reader_url) as conn:
        for value in values:
            if value is not None:
                conn.execute("SELECT set_config('analyst.rows', %s, false)", (value,))
            for table in ("customers", "orders", "order_items"):
                assert conn.execute(f"SELECT COUNT(*) FROM shop.{table}").fetchone()[0] == 0, value
        conn.execute("SELECT set_config('analyst.rows', %s, false)", (good,))
        assert conn.execute("SELECT COUNT(*) FROM shop.customers").fetchone()[0] == 500
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT key FROM row_access.key")


@needs_postgres
@pytest.mark.parametrize("statement", [
    "SELECT COUNT(*) FROM customers, (SELECT set_config('analyst.rows', '{}', true)) AS x",
    "WITH x AS MATERIALIZED (SELECT set_config('analyst.rows', '', true) AS v) "
    "SELECT COUNT(*) FROM customers WHERE (SELECT v FROM x) IS NOT NULL",
    "SET LOCAL analyst.rows = ''; SELECT COUNT(*) FROM customers",
    "SELECT 1; SELECT COUNT(*) FROM customers",
    "SET row_security = off",
])
def test_sql_cannot_widen_the_scope_even_past_the_parser(shop, statement):
    assert shop.run_sql(statement, scope=FRANCE)["ok"] is False
    out = shop._query(statement, (), limit=5, timeout_s=5, scope=FRANCE, one_statement=True)
    assert not out["ok"] or out["rows"] == [] or out["rows"][0][0] in (0, 251)
    assert shop.run_sql("SELECT COUNT(*) FROM customers", scope=FRANCE)["rows"] == [[251]]


@needs_postgres
def test_one_scope_does_not_stay_for_the_next_question(shop):
    """Connections are reused between people."""
    for _ in range(6):
        for scope, n in ((FRANCE, 251), ({}, 500), ({"country": ("Italy",)}, 61)):
            assert shop.run_sql("SELECT COUNT(*) FROM customers", scope=scope)["rows"] == [[n]]


@needs_postgres
def test_a_new_table_or_view_is_closed_until_it_is_protected(shop):
    """A view reads with the rights of its owner, so it walks past the policies."""
    shop.admin.execute("CREATE VIEW shop.all_customers AS SELECT * FROM shop.customers")
    shop.admin.execute("CREATE TABLE shop.salaries AS SELECT 1 AS employee, 9 AS amount")
    shop.admin.execute("GRANT SELECT ON shop.all_customers, shop.salaries TO analyst_sql")
    try:
        for name in ("all_customers", "salaries"):
            query = f"SELECT COUNT(*) FROM {name}"
            assert shop.run_sql(query)["ok"]
            assert "no row-level security" in shop.run_sql(query, scope=FRANCE)["error"]
            assert shop.describe_table(name, FRANCE)["sample_rows"] == []
    finally:
        shop.admin.execute("DROP VIEW shop.all_customers")
        shop.admin.execute("DROP TABLE shop.salaries")


@needs_postgres
def test_other_programs_keep_their_rows(shop):
    """Row security must not empty the tables for the business's own software."""
    import psycopg

    shop.admin.execute("DROP ROLE IF EXISTS till")
    shop.admin.execute("CREATE ROLE till LOGIN PASSWORD 'till-local-only'")
    shop.admin.execute("GRANT USAGE ON SCHEMA shop TO till")
    shop.admin.execute("GRANT SELECT, UPDATE ON shop.customers TO till")
    from analyst_agent import pg_setup

    try:
        with psycopg.connect(pg_setup.role_url(ADMIN_URL, "till", "till-local-only")) as conn:
            assert conn.execute("SELECT COUNT(*) FROM shop.customers").fetchone()[0] == 500
            assert conn.execute("UPDATE shop.customers SET name = name").rowcount == 500
            conn.rollback()
    finally:
        shop.admin.execute("DROP OWNED BY till")
        shop.admin.execute("DROP ROLE till")


@needs_postgres
def test_a_limited_person_learns_nothing_that_the_other_rows_exist():
    """Same answers as a database that only ever had their rows (eval/run_row_access.py)."""
    from run_row_access import run

    lines = (ROOT / "eval" / "row_access.jsonl").read_text("utf-8").splitlines()
    report = run(ADMIN_URL, ["Spain", "Portugal"], [json.loads(x) for x in lines if x])
    assert report["leaks"] == [] and report["reach_hidden_rows"] > 20


@needs_postgres
def test_mcp_client_with_a_limited_role(shop):
    count, estimate = serve(shop, [sql(COUNTRIES), ("estimate_sql", {"sql": COUNTRIES})],
                            role="france")
    assert count["rows"] == [["France", 251]]
    assert "not available" in estimate["error"]  # planner statistics describe every row


class Server:
    """The app on Postgres with one scripted query for every question."""

    def __init__(self, db, query):
        self.store = AppStore()
        self.llms = {
            "router": FakeLLM([tool_turn(("route", {"route": "sql"}))] * 9),
            "sql_writer": FakeLLM([tool_turn(("write_sql", {"sql": query, "tables_used": []}))]
                                  * 9),
            "explainer": FakeLLM([tool_turn(("final_answer", {"answer": "Done."}))] * 9),
        }

        @asynccontextmanager
        async def runtime():
            async with MCPTools.in_process(db, policy=POLICY) as tools:
                yield api.Runtime(
                    agent=GraphAgent(self.llms, tools, checkpointer=InMemorySaver(),
                                     policy=POLICY),
                    keys=KeyStore({hash_key(n): n for n in ("fra", "ana", "mar")},
                                  roles={"fra": "france", "ana": "analyst", "mar": "marketing"}),
                    limiter=RateLimiter(per_minute=100, per_day=1000),
                    policy=POLICY, store=self.store, tokens=JWTVerifier(secret=SECRET),
                )

        self.app = api.create_app(runtime)


def ask(client, credential):
    return client.post("/ask", json={"question": "How many customers per country?"},
                       headers={"Authorization": f"Bearer {credential}"})


@needs_postgres
def test_the_same_question_through_the_api_gives_each_person_their_rows(shop):
    def token(role, rows):
        return jwt.encode({"sub": "u", "exp": time.time() + 60, "analyst_role": role,
                           "analyst_rows": rows}, SECRET, algorithm="HS256")

    server = Server(shop, COUNTRIES)
    with TestClient(server.app) as client:
        assert ask(client, "fra").json()["rows"] == [["France", 251]]
        prompts = json.dumps(server.llms["sql_writer"].calls, default=str)
        prompts += json.dumps(server.llms["explainer"].calls, default=str)
        assert "Germany" not in prompts and "Spain" not in prompts  # not even the schema samples
        assert len(ask(client, "ana").json()["rows"]) == 6
        assert ask(client, token("analyst", {"country": ["Italy"]})).json()["rows"] == [
            ["Italy", 61]]
        # a token cannot add a country to the role
        assert ask(client, token("france", {"country": ["France", "Italy"]})).json()["rows"] == [
            ["France", 251]]
        assert ask(client, token("france", {"country": ["Italy"]})).json()["rows"] == []
        assert ask(client, token("analyst", {"planet": ["Mars"]})).status_code == 403
        big = ask(client, "mar").json()
        assert len(big["rows"]) == 6 and "fewer than 5 people" in big["note"]
    entries = [e for e in server.store.audit_entries() if e["action"] == "ask"]
    assert entries[-1]["detail"]["rows_limited_to"] == {"country": ["France"]}


def test_the_api_refuses_to_start_with_limits_it_cannot_keep(monkeypatch, tmp_path):
    shutil.copy(DEMO_DB, tmp_path / "demo.db")
    for name, value in {"ROLES_PATH": "data/roles.example.json", "APP_DB_PATH": ":memory:",
                        "ACCESS_RULES_PATH": "data/access_rules.json", "DATABASE_URL": "",
                        "DB_PATH": str(tmp_path / "demo.db"), "MCP_URL": ""}.items():
        monkeypatch.setenv(name, value)

    async def start():
        async with api.open_runtime():
            pass

    with pytest.raises(RuntimeError, match="needs Postgres"):
        asyncio.run(start())
    monkeypatch.setenv("MCP_URL", "http://127.0.0.1:9/mcp")
    monkeypatch.delenv("MCP_CALLER_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MCP_CALLER_KEY"):
        asyncio.run(start())
