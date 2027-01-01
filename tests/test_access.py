"""Roles, approvals, tokens and the audit log through the HTTP API."""

import sqlite3
import time
from contextlib import asynccontextmanager
from dataclasses import replace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from analyst_agent import api
from analyst_agent.graph import GraphAgent, GraphLimits
from analyst_agent.llm import FakeLLM, tool_turn
from analyst_agent.mcp_tools import MCPTools
from analyst_agent.policy import Policy, Role
from analyst_agent.security import (
    AuthError,
    JWTVerifier,
    KeyStore,
    RateLimiter,
    hash_key,
    parse_key_entries,
)
from analyst_agent.store import AppStore

SECRET = "a-shared-secret-of-more-than-32-characters"
ROLES = {"ann": "analyst", "max": "manager", "ada": "admin", "zoe": "admin", "sam": "seller"}
LIST = "SELECT id, email FROM people"


@pytest.fixture
def people(tmp_path):
    path = tmp_path / "people.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE people (id INTEGER PRIMARY KEY, email TEXT)")
    conn.executemany("INSERT INTO people VALUES (?, ?)", [(1, "a@x.fr"), (2, "b@x.fr")])
    conn.execute("CREATE TABLE sales (id INTEGER PRIMARY KEY, amount REAL)")
    conn.execute("INSERT INTO sales VALUES (1, 10.0)")
    conn.commit()
    conn.close()
    return path


class Server:
    """The app with scripted SQL. `queries` are written in order, one per model call."""

    def __init__(self, path, queries, tokens=None, limits=None, cost_cap=None):
        self.store = AppStore()
        self.llms = {
            "router": FakeLLM([tool_turn(("route", {"route": "sql"}))] * 9),
            "sql_writer": FakeLLM(
                [tool_turn(("write_sql", {"sql": q, "tables_used": []})) for q in queries]
            ),
            "explainer": FakeLLM([tool_turn(("final_answer", {"answer": "Done."}))] * 9),
        }
        policy = Policy({**Policy().roles, "seller": Role("seller", tables=("sales",))})

        @asynccontextmanager
        async def runtime():
            async with MCPTools.in_process(path) as tools:
                yield api.Runtime(
                    agent=GraphAgent(self.llms, tools, checkpointer=InMemorySaver(),
                                     policy=policy, limits=limits),
                    keys=KeyStore({hash_key(n): n for n in ROLES}, roles=ROLES),
                    limiter=RateLimiter(per_minute=100, per_day=1000),
                    policy=policy, store=self.store, tokens=tokens,
                    monthly_cost_cap=cost_cap,
                )

        self.app = api.create_app(runtime)

    def prompts(self, role):
        return str(self.llms[role].calls)


def ask(client, who, **body):
    return client.post("/ask", json={"question": "q", **body}, headers={"X-API-Key": who})


def test_analyst_gets_masked_rows_and_the_model_never_sees_an_address(people):
    server = Server(people, [LIST])
    with TestClient(server.app) as client:
        body = ask(client, "ann").json()
    assert body["rows"] == [[1, "[hidden]"], [2, "[hidden]"]]
    for role in server.llms:
        assert "@x.fr" not in server.prompts(role)  # schema samples, rows


def test_a_refused_query_goes_back_to_the_writer_with_the_reason(people):
    server = Server(people, ["SELECT upper(email) FROM people", "SELECT COUNT(email) FROM people"])
    with TestClient(server.app) as client:
        body = ask(client, "ann").json()
    assert body["rows"] == [[2]] and body["repairs_used"] == 1
    assert "holds personal data" in server.prompts("sql_writer")


def test_a_role_only_knows_its_own_tables(people):
    server = Server(people, ["SELECT COUNT(*) FROM people"] * 4)
    with TestClient(server.app) as client:
        response = ask(client, "sam")
    assert response.status_code == 422
    first_prompt = server.llms["sql_writer"].calls[0][1]["content"]
    assert "TABLE sales" in first_prompt and "people" not in first_prompt


def test_approval_flow(people):
    server = Server(people, [LIST, LIST])
    with TestClient(server.app) as client:
        def call(method, path, who):
            return client.request(method, path, headers={"X-API-Key": who})

        waiting = ask(client, "max")
        assert waiting.status_code == 202
        body = waiting.json()
        assert body["sql"] == LIST and body["reasons"] == ["It returns personal data."]
        item = f"/approvals/{body['approval_id']}"

        # nothing ran, the conversation is held, and only the right people see the request
        assert "result" not in call("GET", item, "max").json()
        assert ask(client, "max", thread_id=body["thread_id"]).status_code == 409
        assert call("GET", item, "ann").status_code == 404
        assert call("POST", f"{item}/approve", "ann").status_code == 404
        assert call("POST", f"{item}/approve", "max").status_code == 403
        assert len(call("GET", "/approvals?status=pending", "ada").json()) == 1
        assert call("GET", "/approvals", "ann").json() == []

        done = call("POST", f"{item}/approve", "ada")
        assert done.json()["run_status"] == "ok" and "@x.fr" not in done.text
        assert call("POST", f"{item}/reject", "zoe").status_code == 409  # already decided

        result = call("GET", item, "max").json()["result"]
        assert result["rows"] == [[1, "a@x.fr"], [2, "b@x.fr"]]  # the requester may see them
        assert "result" not in call("GET", item, "ada").json()
        assert "@x.fr" not in server.prompts("explainer")  # the model may not
        actions = [(e["action"], e["actor"], e["status"]) for e in server.store.audit_entries()]
    assert actions == [("resume", "max", "ok"), ("review", "ada", "approved"),
                       ("ask", "max", "needs_approval")]


def test_rejected_query_never_runs_and_frees_the_conversation(people):
    server = Server(people, [LIST, "SELECT COUNT(*) FROM sales"])
    with TestClient(server.app) as client:
        body = ask(client, "max").json()
        reject = client.post(f"/approvals/{body['approval_id']}/reject",
                             headers={"X-API-Key": "ada"})
        assert reject.json()["run_status"] == "rejected"
        assert server.llms["explainer"].calls == []
        assert ask(client, "max", thread_id=body["thread_id"]).status_code == 200


def test_an_admin_cannot_approve_their_own_request(people):
    server = Server(people, [LIST])
    item = server.store.request_approval(requester="ada", role="admin", thread="t", question="q",
                                         sql=LIST, reasons=["x"])
    with TestClient(server.app) as client:
        url = f"/approvals/{item['id']}/approve"
        assert client.post(url, headers={"X-API-Key": "ada"}).status_code == 403
        # nothing is waiting behind this request: it expires instead of pretending to run
        assert client.post(url, headers={"X-API-Key": "zoe"}).status_code == 409
    assert server.store.approval(item["id"])["status"] == "expired"


def test_candidates_cannot_run_past_an_approval(people):
    server = Server(people, [LIST] * 6, limits=GraphLimits(candidates=2, max_repairs=0))
    with TestClient(server.app) as client:
        assert ask(client, "max").status_code == 422


def test_audit_log_is_for_admins_and_records_refused_sign_ins(people):
    server = Server(people, ["SELECT COUNT(*) FROM sales"])
    with TestClient(server.app) as client:
        assert ask(client, "wrong-key").status_code == 401
        assert client.post("/ask", json={"question": "q"}).status_code == 401  # not recorded
        ask(client, "ann", question="Orders of a@x.fr?")
        assert client.get("/audit", headers={"X-API-Key": "max"}).status_code == 403
        entries = client.get("/audit", headers={"X-API-Key": "ada"}).json()
    assert [(e["action"], e["status"]) for e in entries] == [("ask", "ok"), ("sign_in", "refused")]
    assert entries[0]["detail"]["question"] == "Orders of [email]?"
    assert server.store.verify_audit() == (2, None)


def test_no_audit_no_answer(people, monkeypatch):
    server = Server(people, ["SELECT COUNT(*) FROM sales"])

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(server.store, "audit", broken)
    with TestClient(server.app, raise_server_exceptions=False) as client:
        assert ask(client, "ann").status_code == 500


def test_usage_and_monthly_cap(people):
    server = Server(people, [LIST, "SELECT COUNT(*) FROM sales"], cost_cap=0.05)
    with TestClient(server.app) as client:
        for llm in server.llms.values():  # every model call costs one cent
            llm.script = [replace(turn, cost_usd=0.01) for turn in llm.script]
        waiting = ask(client, "max").json()  # router and writer: 2 cents
        client.post(f"/approvals/{waiting['approval_id']}/approve", headers={"X-API-Key": "ada"})
        ask(client, "ann")  # 3 more
        assert client.get("/usage", headers={"X-API-Key": "ann"}).status_code == 403
        usage = client.get("/usage", headers={"X-API-Key": "ada"}).json()
        assert usage["questions"] == 2 and usage["cost_usd"] == pytest.approx(0.06)
        assert {u["actor"]: u["questions"] for u in usage["users"]} == {"max": 1, "ann": 1}
        refused = ask(client, "ann")
    assert refused.status_code == 429 and "budget" in refused.json()["detail"]


# ------------------------------------------------------------------ tokens


def token(key=SECRET, algorithm="HS256", **claims):
    base = {"sub": "u1", "exp": time.time() + 60, "iss": "me", "aud": "app"}
    return jwt.encode({**base, **claims}, key, algorithm=algorithm)


def test_token_gives_user_and_role(people):
    verifier = JWTVerifier(SECRET, issuer="me", audience="app")
    server = Server(people, ["SELECT COUNT(*) FROM sales"], tokens=verifier)
    with TestClient(server.app) as client:
        def me(value):
            return client.get("/me", headers={"Authorization": f"Bearer {value}"})

        assert me(token(analyst_role="admin")).json()["role"] == "admin"
        assert me(token()).json() == {"user": "jwt-u1", "role": "analyst", "approve": False,
                                      "admin": False, "see_personal_data": False,
                                      "rows": {}, "min_group_size": 0}
        assert me(token(analyst_role="root")).status_code == 403
        assert me(token(exp=time.time() - 90)).status_code == 401
        assert me("ann").json()["user"] == "ann"  # keys still work


@pytest.mark.parametrize("bad", [
    lambda: token(key="another-secret-of-more-than-32-characters"),
    lambda: token(iss="someone"),
    lambda: token(aud="other"),
    lambda: jwt.encode({"sub": "u1", "exp": time.time() + 60}, None, algorithm="none"),
    lambda: jwt.encode({"exp": time.time() + 60, "iss": "me", "aud": "app"}, SECRET),
    lambda: "a.b.c",
])
def test_bad_tokens_are_refused(bad):
    with pytest.raises(AuthError):
        JWTVerifier(SECRET, issuer="me", audience="app").identify(bad())


def test_public_key_tokens_do_not_accept_a_shared_secret(monkeypatch):
    """With JWKS, a token signed HS256 with the public key as secret must fail."""
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    verifier = JWTVerifier(jwks_url="https://login.example/jwks.json")

    class Key:
        key = private.public_key()

    monkeypatch.setattr(verifier._jwks, "get_signing_key_from_jwt", lambda t: Key)
    assert verifier.identify(token(private, "RS256")).user == "jwt-u1"
    with pytest.raises(AuthError):
        verifier.identify(token())


def test_token_settings_are_checked():
    for kwargs in ({}, {"secret": "short"}, {"secret": SECRET, "jwks_url": "https://x"},
                   {"jwks_url": "http://plain"}):
        with pytest.raises(ValueError):
            JWTVerifier(**kwargs)


def test_roles_in_api_keys(monkeypatch):
    digest = "a" * 64
    assert parse_key_entries(f"bob:{digest}:manager") == {digest: ("bob", "manager")}
    monkeypatch.setenv("API_KEYS", f"bob:{digest}:manager,eve:{'b' * 64}")
    monkeypatch.setenv("ADMIN_USERS", "eve")
    monkeypatch.delenv("AUTH_DISABLED", raising=False)
    store = KeyStore.from_env()
    assert (store.role_of("bob"), store.role_of("eve")) == ("manager", "admin")
    assert KeyStore({}, disabled=True).role_of("local") == "admin"
