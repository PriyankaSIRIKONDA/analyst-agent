"""The graph's database tool: a client of this repository's own read-only MCP server.

The graph never opens the database itself. Every schema lookup and every query goes through
MCP to ``mcp_server.py``, so the guardrails of db.py and the output bounds of tools.py stay the
only path to the data, exactly as for any other MCP client (a desktop assistant, an IDE, ...).

Three ways to reach the server:

* ``MCPTools.stdio(db, docs)``  launches ``python -m analyst_agent.mcp_server`` as a subprocess
  (what the API does);
* ``MCPTools.http(url)``        connects to a server already running with ``--transport http``;
* ``MCPTools.in_process(db, docs)`` builds the server in this process (tests and evals: same
  protocol, no subprocess).
"""

from __future__ import annotations

import json
import os
import secrets
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from analyst_agent.access import CALLER_META, Caller
from analyst_agent.db import DEFAULT_TIMEOUT_S

# What the server subprocess may see. API keys of the parent stay out, except the key of the
# embedding provider when the server has to embed search queries (pgvector store).
BASE_ENV = ("PATH", "PYTHONPATH", "HOME", "LANG", "SQL_DATABASE_URL", "SQL_SCHEMA",
            "ROW_SCOPE_KEY", "ACCESS_RULES_PATH", "ROLES_PATH", "PII_COLUMNS")
RAG_ENV = ("RAG_DATABASE_URL", "EMBED_MODEL", "EMBED_DIM")
EMBED_KEYS = {"gemini/": "GEMINI_API_KEY", "mistral/": "MISTRAL_API_KEY"}


def server_env(with_rag: bool) -> dict[str, str]:
    allowed = set(BASE_ENV)
    if with_rag:
        allowed |= set(RAG_ENV)
        model = os.getenv("EMBED_MODEL") or "gemini/"
        allowed |= {key for prefix, key in EMBED_KEYS.items() if model.startswith(prefix)}
    return {k: v for k, v in os.environ.items() if k in allowed}


class MCPToolError(RuntimeError):
    """The MCP call itself failed (transport or protocol), not the SQL. Worth retrying."""


class MCPTools:
    """Async context manager with one method that matters: ``await call(name, arguments)``."""

    def __init__(self, server, *, read_timeout_s: float = 30.0, caller_key: str | None = None):
        self._server = server
        self._caller_key = caller_key  # shared with the server; signs who a call is for
        self._read_timeout_s = read_timeout_s
        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None
        self.tool_names: set[str] = set()

    # ------------------------------------------------------------------ constructors
    @classmethod
    def stdio(
        cls,
        db_path: str | Path,
        docs_path: str | Path | None = None,
        sql_timeout_s: float = DEFAULT_TIMEOUT_S,
        *,
        docs_store: str = "bm25",
    ) -> MCPTools:
        """Launch the server as a subprocess. With SQL_DATABASE_URL set in this process, the
        server reads Postgres instead of `db_path`; `docs_store="pgvector"` searches rag.chunks.
        """
        args = ["-m", "analyst_agent.mcp_server", "--db", str(db_path)]
        if docs_store == "pgvector":
            args += ["--docs-store", "pgvector"]
        elif docs_path is not None:
            args += ["--docs", str(docs_path)]
        else:
            args += ["--no-docs"]
        args += ["--sql-timeout", str(sql_timeout_s)]
        key = secrets.token_urlsafe(32)  # known to this process and its subprocess only
        env = server_env(docs_store == "pgvector") | {"MCP_CALLER_KEY": key}
        return cls(StdioServerParameters(command=sys.executable, args=args, env=env),
                   caller_key=key)

    @classmethod
    def http(cls, url: str, caller_key: str | None = None) -> MCPTools:
        return cls(url, caller_key=caller_key)

    @classmethod
    def in_process(
        cls,
        db,
        docs=None,
        sql_timeout_s: float = DEFAULT_TIMEOUT_S,
        policy=None,
    ) -> MCPTools:
        """Build the server in this process. `db` and `docs` are what build_server takes:
        paths, a postgresql:// URL, or open objects (tests pass a PgVectorStore)."""
        from analyst_agent.mcp_server import build_server

        key = secrets.token_urlsafe(32)
        return cls(build_server(db, docs, sql_timeout_s=sql_timeout_s, policy=policy,
                                caller_key=key), caller_key=key)

    # ------------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> MCPTools:
        self._stack = AsyncExitStack()
        try:
            self._client = await self._stack.enter_async_context(
                Client(self._server, read_timeout_seconds=self._read_timeout_s)
            )
            listed = await self._client.list_tools()
            self.tool_names = {tool.name for tool in listed.tools}
        except BaseException:
            await self._stack.aclose()
            raise
        return self

    async def __aexit__(self, *exc) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = self._client = None

    @property
    def has_docs(self) -> bool:
        return "search_docs" in self.tool_names

    # ------------------------------------------------------------------ calls
    async def call(self, name: str, arguments: dict | None = None,
                   caller: Caller | None = None) -> dict:
        """Call one tool and return the server's dict: ``{"ok": True, ...}`` or ``{"ok": False,
        "error": ...}``. A rejected or failing query is a normal result, not an exception.
        `caller`: who the call is for. It travels signed, beside the arguments."""
        if self._client is None:
            raise MCPToolError("MCPTools is not open; use `async with`.")
        if name not in self.tool_names:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        meta = None
        if caller is not None:
            if not self._caller_key:  # the server would answer for its own role instead
                raise ValueError("Calls for a role need the server's MCP_CALLER_KEY.")
            meta = {CALLER_META: caller.sign(self._caller_key)}
        try:
            result = await self._client.call_tool(name, arguments or {}, meta=meta)
        except Exception as exc:  # transport or protocol failure
            raise MCPToolError(f"MCP call {name} failed: {type(exc).__name__}: {exc}") from exc
        payload = getattr(result, "structured_content", None)
        if not isinstance(payload, dict):
            texts = [c.text for c in getattr(result, "content", []) if hasattr(c, "text")]
            try:
                payload = json.loads(texts[0]) if texts else {}
            except json.JSONDecodeError:
                payload = {"ok": False, "error": texts[0][:300]}
        payload.setdefault("ok", not getattr(result, "is_error", False))
        return payload
