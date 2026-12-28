"""FastAPI app: the web page (GET /), POST /ask (API key, rate limited), GET /health, GET /ready,
and the correction memory: POST /corrections, GET /corrections,
POST /corrections/{id}/approve|reject.

Run with:  uvicorn analyst_agent.api:app

At start-up the app opens, once:
* the MCP server over the database (a stdio subprocess, or MCP_URL if set),
* the checkpointer (Postgres when DATABASE_URL is set, else memory),
* Langfuse tracing when its keys are set,
* the correction memory (KNOWLEDGE_PATH, default data/knowledge.db; empty turns it off),
and builds the LangGraph agent with the models from models.py.

Settings (environment or .env): DB_PATH, DOCS_PATH, MCP_URL, DATABASE_URL, SQL_DATABASE_URL,
DOCS_STORE, RAG_DATABASE_URL, EMBED_MODEL, EMBED_DIM, MODEL*, API_KEYS, AUTH_DISABLED,
RATE_LIMIT_PER_MINUTE, DAILY_QUERY_CAP, LANGFUSE_*, KNOWLEDGE_PATH, ADMIN_USERS, PUBLIC_DEMO,
DEMO_QUERIES_PER_VISITOR, DEMO_DAILY_CAP, TRUST_PROXY.

With PUBLIC_DEMO=true a visitor without a key can ask a few questions (security.DemoAccess).
Only switch it on over demo data.

Anyone with a key can propose a correction; only the key names listed in ADMIN_USERS
(comma-separated) can approve or reject one. Only approved corrections reach the model.

With SQL_DATABASE_URL set, the MCP server queries Postgres as the SELECT-only role instead of
the SQLite file; with DOCS_STORE=pgvector it searches the documents in Postgres.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from analyst_agent.agent import AgentAnswer
from analyst_agent.checkpoint import open_checkpointer
from analyst_agent.graph import GraphAgent, dry_run_sql
from analyst_agent.knowledge import KnowledgeError, KnowledgeStore
from analyst_agent.mcp_tools import MCPTools
from analyst_agent.models import ModelConfig
from analyst_agent.observability import setup_tracing
from analyst_agent.security import DEMO_PREFIX, DemoAccess, KeyStore, RateLimiter

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
WEB = Path(__file__).resolve().parent / "web"

log = logging.getLogger("analyst_agent.api")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)

# HTTP status for each run status that has no answer.
FAILURE_CODES = {"timeout": 504, "llm_error": 502, "tool_error": 502}
PUBLIC_ERRORS = {
    "timeout": "The answer took too long. Please try again.",
    "llm_error": "The language model is unavailable. Please try again later.",
    "tool_error": "The database is unavailable. Please try again later.",
    "sql_error": "I could not write a working query for this question. Try rephrasing it.",
    "max_steps": "I could not finish within the step limit. Try a simpler question.",
}

# Shown as buttons on the web page, over the demo shop.
EXAMPLES = [
    "Which 5 products generated the most revenue?",
    "How many orders were placed in each month of 2024?",
    "How many VIP customers do we have?",
    "How long do customers have to return a product?",
    "Quel est le chiffre d'affaires par année ?",
]
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src 'self'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


# ------------------------------------------------------------------ runtime


@dataclass
class Runtime:
    """Everything a request needs, created once per process."""

    agent: GraphAgent
    keys: KeyStore
    limiter: RateLimiter
    callbacks: list = field(default_factory=list)
    info: dict = field(default_factory=dict)  # shown by /ready, no secrets
    knowledge: KnowledgeStore | None = None
    admins: set[str] = field(default_factory=set)  # key names that may approve corrections
    demo: DemoAccess | None = None  # visitors without a key, on a public demo
    examples: list[str] = field(default_factory=list)  # buttons on the web page

    def is_admin(self, user: str) -> bool:
        # With AUTH_DISABLED (local development) the single local user is the admin.
        return user in self.admins or (self.keys.disabled and user == "local")


def parse_admins(value: str | None) -> set[str]:
    return {name.strip() for name in (value or "").split(",") if name.strip()}


@asynccontextmanager
async def open_runtime():
    """Build the Runtime from the environment. Used as the app's lifespan."""
    async with AsyncExitStack() as stack:
        db_path = ROOT / os.getenv("DB_PATH", "data/demo.db")
        uses_demo_data = db_path == ROOT / "data" / "demo.db"
        docs_env = os.getenv("DOCS_PATH", "data/docs")
        docs_path = ROOT / docs_env if docs_env else None
        mcp_url = os.getenv("MCP_URL")
        docs_store = os.getenv("DOCS_STORE", "bm25")
        tools = (
            MCPTools.http(mcp_url)
            if mcp_url
            else MCPTools.stdio(db_path, docs_path, docs_store=docs_store)
        )
        await stack.enter_async_context(tools)
        checkpointer, kind = await stack.enter_async_context(
            open_checkpointer(os.getenv("DATABASE_URL"))
        )
        models = ModelConfig.from_env()
        callbacks = setup_tracing()
        knowledge_env = os.getenv("KNOWLEDGE_PATH", "data/knowledge.db")
        knowledge = KnowledgeStore(ROOT / knowledge_env) if knowledge_env else None
        if knowledge is not None:
            stack.callback(knowledge.close)
        yield Runtime(
            agent=GraphAgent(
                models.clients(), tools, checkpointer=checkpointer, knowledge=knowledge
            ),
            knowledge=knowledge,
            admins=parse_admins(os.getenv("ADMIN_USERS")),
            keys=KeyStore.from_env(),
            limiter=RateLimiter.from_env(),
            demo=DemoAccess.from_env(),
            examples=EXAMPLES if uses_demo_data else [],
            callbacks=callbacks,
            info={
                "checkpointer": kind,
                "mcp": "http" if mcp_url else "stdio",
                "database": "postgres" if os.getenv("SQL_DATABASE_URL") else "sqlite",
                "docs_store": docs_store if docs_path or docs_store == "pgvector" else "none",
                "models": models.describe(),
                "tracing": bool(callbacks),
                "corrections": knowledge is not None,
            },
        )


# ------------------------------------------------------------------ schemas


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Pass the thread_id of an earlier answer to ask a follow-up question.
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


class AskResponse(BaseModel):
    request_id: str
    thread_id: str
    status: str
    answer: AgentAnswer
    steps: int
    repairs_used: int
    latency_ms: float
    cost_usd: float | None
    # ids of the approved corrections the SQL writer was shown for this question
    corrections_used: list[int] = Field(default_factory=list)
    # numbers in the answer that are not in the data it was written from: treat with care
    unsupported_numbers: list[str] = Field(default_factory=list)
    # the data behind the answer, as shown to the model (at most 50 rows)
    columns: list[str] = Field(default_factory=list)
    rows: list[list] = Field(default_factory=list)
    truncated: bool = False


class CorrectionRequest(BaseModel):
    kind: str = Field(pattern=r"^(query|rule)$")
    question: str = Field(default="", max_length=4000)
    sql: str = Field(default="", max_length=4000)
    text: str = Field(default="", max_length=4000)


# ------------------------------------------------------------------ app


def create_app(runtime_factory=open_runtime) -> FastAPI:
    """`runtime_factory` is an async context manager yielding a Runtime (tests pass a fake)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with runtime_factory() as runtime:
            app.state.runtime = runtime
            yield

    app = FastAPI(title="Analyst Agent", lifespan=lifespan)

    @app.middleware("http")
    async def request_id_and_log(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if 0 < len(incoming) <= 64 else uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.user = None
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        if not request.url.path.startswith(("/docs", "/redoc")):  # Swagger loads from a CDN
            response.headers.update(SECURITY_HEADERS)
        log.info(json.dumps({
            "event": "request",
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "ms": round((time.perf_counter() - start) * 1000, 1),
            "user": request.state.user,
        }))
        return response

    def runtime_of(request: Request) -> Runtime:
        return request.app.state.runtime

    def authenticate(
        request: Request,
        response: Response,
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> str:
        runtime = runtime_of(request)
        if not runtime.keys.configured and runtime.demo is None:
            raise HTTPException(503, "No API keys are configured on this server.")
        key = x_api_key
        if not key and authorization and authorization.lower().startswith("bearer "):
            key = authorization[7:].strip()
        user = runtime.keys.identify(key)
        if user is None and not key and runtime.demo is not None:
            peer = request.client.host if request.client else None
            visitor = runtime.demo.visitor(peer, request.headers.get("x-forwarded-for"))
            request.state.user = visitor
            wait = runtime.demo.check(visitor)
            if wait is not None:
                raise HTTPException(429, "The demo's question limit is reached.",
                                    headers={"Retry-After": str(wait)})
            return visitor
        if user is None:
            raise HTTPException(401, "Missing or invalid API key.",
                                headers={"WWW-Authenticate": "Bearer"})
        request.state.user = user
        wait = runtime.limiter.check(user)
        if wait is not None:
            raise HTTPException(429, "Rate limit reached.", headers={"Retry-After": str(wait)})
        return user

    def member(user: str = Depends(authenticate)) -> str:
        """A caller with a key. Demo visitors can only ask questions."""
        if user.startswith(DEMO_PREFIX):
            raise HTTPException(403, "This needs an API key.")
        return user

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(WEB / "index.html")

    @app.get("/meta")
    def meta(request: Request) -> dict:
        """What the web page needs to know before the first question."""
        runtime = runtime_of(request)
        return {
            "public_demo": runtime.demo is not None,
            "needs_key": not runtime.keys.disabled and runtime.demo is None,
            "examples": runtime.examples,
        }

    @app.get("/health")
    def health() -> dict:
        """Liveness: the process answers."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request) -> dict:
        """Readiness: the MCP tools and the checkpointer are open."""
        return {"status": "ready", **runtime_of(request).info}

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request, user: str = Depends(authenticate)):
        runtime = runtime_of(request)
        # Threads are private to their key: the stored id is prefixed with the key's name.
        public_thread = body.thread_id or uuid.uuid4().hex
        result = await runtime.agent.arun(
            body.question, thread_id=f"{user}:{public_thread}", callbacks=runtime.callbacks
        )
        log.info(json.dumps({
            "event": "answer",
            "request_id": request.state.request_id,
            "status": result.status,
            "llm_calls": result.steps,
            "repairs": result.repairs_used,
            "cost_usd": result.cost_usd,
            "ms": round(result.latency_ms, 1),
            "unsupported_numbers": len(result.unsupported_numbers),
            "error": result.error,  # full error in the log only
        }))
        if result.answer is None:
            # Provider and stack details stay in the log; the client gets the status and an id.
            detail = {
                "status": result.status,
                "error": PUBLIC_ERRORS.get(result.status, "No answer could be produced."),
                "request_id": request.state.request_id,
            }
            raise HTTPException(FAILURE_CODES.get(result.status, 422), detail)
        return AskResponse(
            request_id=request.state.request_id,
            thread_id=public_thread,
            status=result.status,
            answer=result.answer,
            steps=result.steps,
            repairs_used=result.repairs_used,
            latency_ms=result.latency_ms,
            cost_usd=result.cost_usd,
            corrections_used=result.knowledge_used,
            unsupported_numbers=result.unsupported_numbers,
            columns=result.columns,
            rows=result.rows,
            truncated=result.truncated,
        )

    def knowledge_of(request: Request) -> KnowledgeStore:
        store = runtime_of(request).knowledge
        if store is None:
            raise HTTPException(404, "The correction memory is turned off on this server.")
        return store

    def require_admin(request: Request, user: str) -> None:
        if not runtime_of(request).is_admin(user):
            raise HTTPException(403, "Only an admin can approve or reject corrections.")

    @app.post("/corrections", status_code=201)
    def propose_correction(
        body: CorrectionRequest, request: Request, user: str = Depends(member)
    ) -> dict:
        """Propose a verified query or a rule. It stays pending until an admin approves it."""
        store = knowledge_of(request)
        try:
            item = store.propose(
                body.kind, author=user, question=body.question, sql=body.sql, text=body.text
            )
        except KnowledgeError as exc:
            raise HTTPException(422, str(exc)) from exc
        return item.to_dict()

    @app.get("/corrections")
    def list_corrections(
        request: Request,
        status: str | None = Query(default=None, pattern=r"^(pending|approved|rejected)$"),
        user: str = Depends(member),
    ) -> list[dict]:
        return [item.to_dict() for item in knowledge_of(request).list(status)]

    @app.post("/corrections/{item_id}/approve")
    async def approve_correction(
        item_id: int, request: Request, user: str = Depends(member)
    ) -> dict:
        """Admin only. A query's SQL must still run against the database (planned, no rows)."""
        store = knowledge_of(request)
        require_admin(request, user)
        item = store.get(item_id)
        if item is None:
            raise HTTPException(404, f"No correction {item_id}.")
        if item.kind == "query" and item.status == "pending":
            output = await runtime_of(request).agent.tools.call(
                "run_sql", {"sql": dry_run_sql(item.sql)}
            )
            if not output.get("ok"):
                raise HTTPException(
                    422, f"The SQL does not run: {output.get('error', 'unknown error')}"
                )
        try:
            return store.approve(item_id, reviewer=user).to_dict()
        except KnowledgeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/corrections/{item_id}/reject")
    def reject_correction(
        item_id: int, request: Request, user: str = Depends(member)
    ) -> dict:
        """Admin only. Rejecting an approved correction withdraws it from the model."""
        store = knowledge_of(request)
        require_admin(request, user)
        if store.get(item_id) is None:
            raise HTTPException(404, f"No correction {item_id}.")
        try:
            return store.reject(item_id, reviewer=user).to_dict()
        except KnowledgeError as exc:
            raise HTTPException(409, str(exc)) from exc

    return app


app = create_app()
