"""Correction memory: the store, what the SQL writer sees, and the API endpoints."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from analyst_agent import api
from analyst_agent.graph import GraphAgent
from analyst_agent.knowledge import KnowledgeError, KnowledgeStore, format_for_prompt
from analyst_agent.mcp_tools import MCPTools
from analyst_agent.security import KeyStore, RateLimiter, hash_key
from test_api import good_llms
from test_graph import answer, ask, fake, route, write

REVENUE_SQL = "SELECT SUM(price) FROM items WHERE price > 10"


@pytest.fixture
def store():
    s = KnowledgeStore()
    yield s
    s.close()


# --------------------------------------------------------------------- store


def test_new_corrections_are_pending_and_need_approval(store):
    item = store.propose("query", author="bob", question="Revenue from tools?", sql=REVENUE_SQL)
    assert item.status == "pending" and item.author == "bob" and item.reviewer is None
    assert store.search("revenue from tools") == []  # pending items never reach the model
    approved = store.approve(item.id, reviewer="alice")
    assert approved.status == "approved" and approved.reviewer == "alice"
    assert [i.id for i in store.search("revenue from tools")] == [item.id]


def test_query_corrections_must_be_read_only(store):
    with pytest.raises(KnowledgeError, match="Only SELECT"):
        store.propose("query", author="bob", question="wipe", sql="DELETE FROM items")
    with pytest.raises(KnowledgeError, match="one SQL statement"):
        store.propose("query", author="bob", question="q", sql="SELECT 1; DROP TABLE items")


def test_incomplete_corrections_are_refused(store):
    with pytest.raises(KnowledgeError):
        store.propose("query", author="bob", question="no sql")
    with pytest.raises(KnowledgeError):
        store.propose("rule", author="bob")
    with pytest.raises(KnowledgeError):
        store.propose("hint", author="bob", text="x")


def test_rejected_items_leave_the_model_and_stay_rejected(store):
    rule = store.propose("rule", author="bob", text="Prices are in euros, never convert them.")
    store.approve(rule.id, reviewer="alice")
    assert store.search("convert prices to euros")
    store.reject(rule.id, reviewer="alice")
    assert store.search("convert prices to euros") == []
    with pytest.raises(KnowledgeError, match="propose it again"):
        store.approve(rule.id, reviewer="alice")


def test_search_keeps_only_related_items_best_first(store):
    ids = []
    for question, sql in [
        ("Revenue from tools?", REVENUE_SQL),
        ("How many items cost nothing?", "SELECT COUNT(*) FROM items WHERE price = 0"),
        ("Most expensive item?", "SELECT name FROM items ORDER BY price DESC LIMIT 1"),
    ]:
        item = store.propose("query", author="bob", question=question, sql=sql)
        store.approve(item.id, reviewer="alice")
        ids.append(item.id)
    found = store.search("how many items cost nothing", k=2)
    assert found[0].id == ids[1]
    assert store.search("weather in Paris") == []  # unrelated: nothing is shown


def test_uses_are_counted_and_the_store_persists(tmp_path):
    path = tmp_path / "knowledge.db"
    first = KnowledgeStore(path)
    item = first.propose("rule", author="bob", text="Stock counts units, not boxes.")
    first.approve(item.id, reviewer="alice")
    first.record_use([item.id, item.id])
    first.close()
    second = KnowledgeStore(path)
    assert second.get(item.id).uses == 2
    assert second.list("approved")[0].text == "Stock counts units, not boxes."
    second.close()


def test_prompt_block_lists_rules_then_examples(store):
    q = store.propose("query", author="b", question="Revenue from tools?", sql=REVENUE_SQL,
                      text="Revenue is the sum of price.")
    r = store.propose("rule", author="b", text="Prices are in euros.")
    block = format_for_prompt([store.get(q.id), store.get(r.id)])
    assert block.index("Rule: Prices are in euros.") < block.index("Example question")
    assert REVENUE_SQL in block and "Note: Revenue is the sum of price." in block
    assert format_for_prompt([]) == ""


# --------------------------------------------------------------------- graph


def run_with_knowledge(db, docs_file, store, question):
    llms = fake([route()], [write(REVENUE_SQL)], [answer("Done.")])

    async def go():
        async with MCPTools.in_process(db.path, docs_file) as tools:
            agent = GraphAgent(llms, tools, knowledge=store)
            return await agent.arun(question, thread_id="t")

    return asyncio.run(go()), llms["sql_writer"].calls[0][1]["content"]


def test_writer_sees_approved_corrections_only(db, docs_file, store):
    approved = store.propose("query", author="b", question="Revenue from tools?", sql=REVENUE_SQL)
    store.approve(approved.id, reviewer="alice")
    pending = store.propose("rule", author="b", text="Revenue excludes tools sold at a discount.")
    result, prompt = run_with_knowledge(db, docs_file, store, "What is the revenue from tools?")
    assert result.status == "ok"
    assert "Verified by your team" in prompt and REVENUE_SQL in prompt
    assert "discount" not in prompt  # the pending rule is not shown
    assert result.knowledge_used == [approved.id]
    assert store.get(approved.id).uses == 1 and store.get(pending.id).uses == 0


def test_writer_prompt_is_unchanged_without_a_match(db, docs_file, store):
    item = store.propose("rule", author="b", text="Fiscal year starts in April.")
    store.approve(item.id, reviewer="alice")
    result, prompt = run_with_knowledge(db, docs_file, store, "List the colours of the items")
    assert "Verified by your team" not in prompt
    assert result.knowledge_used == []


def test_agent_without_knowledge_works_as_before(db, docs_file):
    llms = fake([route()], [write("SELECT COUNT(*) FROM items")], [answer("20")])
    (result,) = ask(db, docs_file, llms, ["How many items?"], checkpointer=InMemorySaver())
    assert result.status == "ok" and result.knowledge_used == []


# ----------------------------------------------------------------------- API

ADMIN, MEMBER = "aa_admin_key", "aa_member_key"


@pytest.fixture
def client(db, docs_file):
    store = KnowledgeStore()

    @asynccontextmanager
    async def runtime():
        async with MCPTools.in_process(db.path, docs_file) as tools:
            yield api.Runtime(
                agent=GraphAgent(good_llms(), tools, checkpointer=InMemorySaver(),
                                 knowledge=store),
                keys=KeyStore({hash_key(ADMIN): "alice", hash_key(MEMBER): "bob"},
                              roles={"alice": "admin"}),
                limiter=RateLimiter(per_minute=100, per_day=100),
                knowledge=store,
            )

    with TestClient(api.create_app(runtime)) as c:
        yield c
    store.close()


def post(client, path, key, json=None):
    return client.post(path, json=json, headers={"X-API-Key": key})


def test_member_proposes_admin_approves(client):
    body = {"kind": "query", "question": "How many items?", "sql": "SELECT COUNT(*) FROM items"}
    created = post(client, "/corrections", MEMBER, body)
    assert created.status_code == 201 and created.json()["status"] == "pending"
    item_id = created.json()["id"]
    assert post(client, f"/corrections/{item_id}/approve", MEMBER).status_code == 403
    approved = post(client, f"/corrections/{item_id}/approve", ADMIN)
    assert approved.status_code == 200 and approved.json()["reviewer"] == "alice"
    listed = client.get("/corrections?status=approved", headers={"X-API-Key": MEMBER})
    assert [i["id"] for i in listed.json()] == [item_id]
    asked = post(client, "/ask", MEMBER, {"question": "How many items are there?"})
    assert asked.status_code == 200 and asked.json()["corrections_used"] == [item_id]


def test_approval_refuses_sql_that_does_not_run(client):
    body = {"kind": "query", "question": "q", "sql": "SELECT nope FROM missing_table"}
    item_id = post(client, "/corrections", MEMBER, body).json()["id"]
    refused = post(client, f"/corrections/{item_id}/approve", ADMIN)
    assert refused.status_code == 422 and "does not run" in refused.json()["detail"]


def test_bad_corrections_and_missing_keys(client):
    assert post(client, "/corrections", MEMBER,
                {"kind": "query", "question": "q", "sql": "DROP TABLE items"}).status_code == 422
    assert client.post("/corrections", json={"kind": "rule", "text": "x"}).status_code == 401
    assert post(client, "/corrections/999/approve", ADMIN).status_code == 404


def test_reject_withdraws_an_approved_rule(client):
    created = post(client, "/corrections", MEMBER, {"kind": "rule", "text": "Use euros."})
    item_id = created.json()["id"]
    post(client, f"/corrections/{item_id}/approve", ADMIN)
    assert post(client, f"/corrections/{item_id}/reject", ADMIN).json()["status"] == "rejected"
    assert post(client, f"/corrections/{item_id}/approve", ADMIN).status_code == 409
