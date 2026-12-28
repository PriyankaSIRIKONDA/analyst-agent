"""The web page, the public demo and the deploy smoke test."""

import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from analyst_agent import api
from analyst_agent.graph import GraphAgent
from analyst_agent.mcp_tools import MCPTools
from analyst_agent.security import (
    DemoAccess,
    KeyStore,
    RateLimiter,
    hash_key,
    parse_api_keys,
)
from test_api import KEY, good_llms

ROOT = Path(__file__).resolve().parents[1]


def demo_access(visitor=2, everyone=3, trust_proxy=True):
    return DemoAccess(RateLimiter(100, visitor), RateLimiter(100, everyone), trust_proxy)


@pytest.fixture
def make_app(db, docs_file):
    def make(demo=None, n=1):
        @asynccontextmanager
        async def runtime():
            async with MCPTools.in_process(db.path, docs_file) as tools:
                yield api.Runtime(
                    agent=GraphAgent(good_llms(n), tools, checkpointer=InMemorySaver()),
                    keys=KeyStore({hash_key(KEY): "alice"}),
                    limiter=RateLimiter(per_minute=100, per_day=100),
                    demo=demo,
                    examples=["How many items?"],
                )

        return api.create_app(runtime)

    return make


def test_page_and_its_files_are_served_with_a_strict_policy(make_app):
    with TestClient(make_app()) as client:
        page = client.get("/")
        assert page.status_code == 200 and "Ask your business data" in page.text
        assert "script-src 'self'" in page.headers["Content-Security-Policy"]
        for path in re.findall(r'(?:href|src)="(/static/[^"]+)"', page.text):
            assert client.get(path).status_code == 200
        meta = client.get("/meta").json()
    assert meta == {"public_demo": False, "needs_key": True, "examples": ["How many items?"]}


def test_page_never_builds_html_from_strings():
    """Answers and rows are untrusted text, so the script may not use innerHTML and friends."""
    script = (ROOT / "src" / "analyst_agent" / "web" / "app.js").read_text("utf-8")
    code = re.sub(r"//[^\n]*", "", script)
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", code)


def test_answer_carries_its_rows(make_app):
    with TestClient(make_app()) as client:
        body = client.post("/ask", json={"question": "q"}, headers={"X-API-Key": KEY}).json()
    assert body["columns"] == ["COUNT(*)"] and body["rows"] == [[20]]
    assert body["truncated"] is False


def ask(client, address, **headers):
    return client.post("/ask", json={"question": "q"},
                       headers={"X-Forwarded-For": address, **headers})


def test_demo_visitors_have_their_own_limit_and_a_shared_cap(make_app):
    with TestClient(make_app(demo_access(), n=4)) as client:
        assert [ask(client, "1.1.1.1").status_code for _ in range(3)] == [200, 200, 429]
        assert ask(client, "2.2.2.2").status_code == 200
        assert ask(client, "3.3.3.3").status_code == 429  # the cap of 3 for everyone
        assert ask(client, "3.3.3.3", **{"X-API-Key": KEY}).status_code == 200  # a key is not demo


def test_a_made_up_forwarded_address_does_not_reset_the_limit(make_app):
    with TestClient(make_app(demo_access(visitor=1, everyone=10), n=2)) as client:
        assert ask(client, "9.9.9.1, 1.1.1.1").status_code == 200
        assert ask(client, "9.9.9.2, 1.1.1.1").status_code == 429


def test_demo_visitors_cannot_touch_corrections_and_a_bad_key_is_refused(make_app):
    with TestClient(make_app(demo_access())) as client:
        assert client.get("/corrections").status_code == 403
        assert ask(client, "1.1.1.1", **{"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/meta").json()["public_demo"] is True


def test_demo_settings(monkeypatch):
    monkeypatch.delenv("PUBLIC_DEMO", raising=False)
    assert DemoAccess.from_env() is None
    monkeypatch.setenv("PUBLIC_DEMO", "true")
    monkeypatch.setenv("DEMO_DAILY_CAP", "7")
    demo = DemoAccess.from_env()
    assert demo.everyone.per_day == 7 and demo.trust_proxy is False
    name = demo.visitor("1.1.1.1", "2.2.2.2")
    assert name == demo.visitor("1.1.1.1", None) and "1.1.1.1" not in name
    with pytest.raises(ValueError, match="demo-"):
        parse_api_keys(f"demo-x:{'a' * 64}")


def test_smoke_test_script_against_a_running_server(make_app, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "deploy"))
    import smoke_test

    server = uvicorn.Server(uvicorn.Config(make_app(demo_access(9, 9), n=2), port=0,
                                           log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        pass
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    try:
        monkeypatch.setattr(smoke_test, "EXPECTED", "20")
        assert smoke_test.main([url]) == 0
        monkeypatch.setattr(smoke_test, "EXPECTED", "70")
        assert smoke_test.main([url]) == 1
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert "wrong answer" in capsys.readouterr().out
