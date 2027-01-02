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

Every caller has a role (policy.py): from the API key, from the token (JWT), or `demo` for a public
visitor. A query that needs a human is answered with 202 and an approval id:

    GET  /approvals                    your own requests (reviewers: everyone's)
    GET  /approvals/{id}               the state of one; the requester also gets the answer
    POST /approvals/{id}/approve       reviewers only, and never your own request
    POST /approvals/{id}/reject

Each question, decision and refused sign-in is written to the audit log (GET /audit, admins). The
entry is written before the answer is sent: no record, no answer.

Did the answer help? (success.py)

    POST /answers/{id}/feedback        {"value": "helpful" | "wrong" | "unclear"}, your own answers
    GET  /quality                      admins: how many answers nobody had to ask again

Settings (environment or .env): DB_PATH, DOCS_PATH, MCP_URL, DATABASE_URL, SQL_DATABASE_URL,
DOCS_STORE, RAG_DATABASE_URL, EMBED_MODEL, EMBED_DIM, MODEL*, API_KEYS, AUTH_DISABLED,
RATE_LIMIT_PER_MINUTE, DAILY_QUERY_CAP, LANGFUSE_*, KNOWLEDGE_PATH, ADMIN_USERS, PUBLIC_DEMO,
DEMO_QUERIES_PER_VISITOR, DEMO_DAILY_CAP, TRUST_PROXY, JWT_*, ROLES_PATH, PII_COLUMNS, APP_DB_PATH.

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
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from analyst_agent.access import Caller, narrow
from analyst_agent.agent import AgentAnswer
from analyst_agent.checkpoint import open_checkpointer
from analyst_agent.graph import GraphAgent, GraphResult, dry_run_sql
from analyst_agent.knowledge import KnowledgeError, KnowledgeStore
from analyst_agent.mcp_tools import MCPTools
from analyst_agent.models import ModelConfig
from analyst_agent.observability import setup_tracing
from analyst_agent.pii import mask_text
from analyst_agent.policy import Policy, PolicyError, Role
from analyst_agent.security import (
    DEMO_PREFIX,
    AuthError,
    DemoAccess,
    Identity,
    JWTVerifier,
    KeyStore,
    RateLimiter,
)
from analyst_agent.store import AppStore
from analyst_agent.success import HELPFUL, UNCLEAR, WRONG, labelled, report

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
FAILURE_CODES = {"timeout": 504, "llm_error": 502, "tool_error": 502, "rejected": 403}
PUBLIC_ERRORS = {
    "timeout": "The answer took too long. Please try again.",
    "llm_error": "The language model is unavailable. Please try again later.",
    "tool_error": "The database is unavailable. Please try again later.",
    "sql_error": "I could not write a working query for this question. Try rephrasing it.",
    "rejected": "A reviewer rejected this query.",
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
    demo: DemoAccess | None = None  # visitors without a key, on a public demo
    examples: list[str] = field(default_factory=list)  # buttons on the web page
    policy: Policy = field(default_factory=Policy)
    store: AppStore = field(default_factory=AppStore)  # audit log and approvals
    tokens: JWTVerifier | None = None
    monthly_cost_cap: float | None = None  # USD for the whole install; None: no cap

    @property
    def signs_in(self) -> bool:
        """True when there is some way for a caller to be recognised."""
        return self.keys.configured or self.tokens is not None or self.demo is not None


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
        policy = Policy.from_env(ROOT)
        if mcp_url and not os.getenv("MCP_CALLER_KEY"):
            raise RuntimeError("MCP_URL needs MCP_CALLER_KEY, the same one as the MCP server: it "
                               "proves to the server which person a question is for.")
        if not mcp_url and not os.getenv("SQL_DATABASE_URL"):
            limited = [r.name for r in policy.roles.values() if r.rows]
            if limited:
                raise RuntimeError(f"Roles {limited} are limited to some rows, which needs "
                                   "Postgres (SQL_DATABASE_URL).")
        tools = (
            MCPTools.http(mcp_url, os.getenv("MCP_CALLER_KEY"))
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
        keys = KeyStore.from_env()
        for role in set(keys.roles.values()):
            policy.role(role)  # a typo in API_KEYS stops the start, not the first question
        store = AppStore.from_env()
        stack.callback(store.close)
        yield Runtime(
            agent=GraphAgent(
                models.clients(), tools, checkpointer=checkpointer, knowledge=knowledge,
                policy=policy,
            ),
            knowledge=knowledge,
            policy=policy,
            store=store,
            tokens=JWTVerifier.from_env(),
            monthly_cost_cap=float(os.getenv("MONTHLY_COST_CAP") or 0) or None,
            keys=keys,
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
                "audit": "postgres" if store.postgres else "sqlite",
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
    answer_id: str = ""  # for POST /answers/{id}/feedback
    note: str = ""  # e.g. that groups of fewer than 5 people are left out


class ApprovalNeeded(BaseModel):
    """The 202 answer of /ask: the query waits for a reviewer."""

    request_id: str
    thread_id: str
    status: str = "needs_approval"
    approval_id: str
    sql: str
    reasons: list[str]


class Feedback(BaseModel):
    value: str = Field(pattern=f"^({HELPFUL}|{WRONG}|{UNCLEAR})$")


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

    def recognise(runtime: Runtime, key: str | None) -> Identity:
        if key and runtime.tokens is not None and runtime.tokens.looks_like_token(key):
            return runtime.tokens.identify(key)
        name = runtime.keys.identify(key)
        if name is None:
            raise AuthError("Missing or invalid API key.")
        return Identity(name, runtime.keys.role_of(name))

    def refuse(request: Request, runtime: Runtime, user: str, code: int, why: str) -> NoReturn:
        """Record a refused sign-in, then answer it. Only attempts with a credential are recorded:
        anonymous scans would fill the log."""
        if request.headers.get("x-api-key") or request.headers.get("authorization"):
            runtime.store.audit("sign_in", actor=user, status="refused",
                                request_id=request.state.request_id,
                                detail={"why": why, "path": request.url.path})
        raise HTTPException(code, why, headers={"WWW-Authenticate": "Bearer"})

    def authenticate(
        request: Request,
        response: Response,
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> Identity:
        runtime = runtime_of(request)
        if not runtime.signs_in:
            raise HTTPException(503, "No API keys are configured on this server.")
        key = x_api_key
        if not key and authorization and authorization.lower().startswith("bearer "):
            key = authorization[7:].strip()
        if not key and runtime.demo is not None and not runtime.keys.disabled:
            peer = request.client.host if request.client else None
            visitor = runtime.demo.visitor(peer, request.headers.get("x-forwarded-for"))
            request.state.user = visitor
            wait = runtime.demo.check(visitor)
            if wait is not None:
                raise HTTPException(429, "The demo's question limit is reached.",
                                    headers={"Retry-After": str(wait)})
            return Identity(visitor, "demo")
        try:
            who = recognise(runtime, key)
            role = runtime.policy.role(who.role)
            unknown = set(who.rows) - set(runtime.policy.rules.rows)
            if unknown:
                raise PolicyError(f"This server cannot limit rows by {sorted(unknown)}.")
        except PolicyError as exc:
            refuse(request, runtime, who.user, 403, str(exc))
        except AuthError as exc:
            refuse(request, runtime, "unknown", 401, str(exc))
        request.state.user = who.user
        wait = runtime.limiter.check(who.user)
        if wait is not None:
            raise HTTPException(429, "Rate limit reached.", headers={"Retry-After": str(wait)})
        return Identity(who.user, role.name, narrow(role.rows, who.rows))

    def member(who: Identity = Depends(authenticate)) -> Identity:
        """A caller with a key or a token. Demo visitors can only ask questions."""
        if who.user.startswith(DEMO_PREFIX):
            raise HTTPException(403, "This needs an API key.")
        return who

    def role_of(request: Request, who: Identity) -> Role:
        return runtime_of(request).policy.role(who.role)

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

    @app.get("/me")
    def me(request: Request, who: Identity = Depends(member)) -> dict:
        """The caller and what their role may do."""
        role = role_of(request, who)
        return {"user": who.user, "role": role.name, "approve": role.approve, "admin": role.admin,
                "see_personal_data": role.see_personal_data,
                "rows": who.rows, "min_group_size": role.min_group_size}

    @app.get("/health")
    def health() -> dict:
        """Liveness: the process answers."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request) -> dict:
        """Readiness: the MCP tools and the checkpointer are open."""
        return {"status": "ready", **runtime_of(request).info}

    async def record(request: Request, who: Identity, action: str, status: str, **detail) -> None:
        await run_in_threadpool(
            runtime_of(request).store.audit, action, actor=who.user, role=who.role,
            status=status, request_id=request.state.request_id, detail=detail,
        )

    async def record_answer(request: Request, who: Identity, action: str, result: GraphResult,
                            **detail) -> None:
        """The answer in the audit log (masked) and in the server log (no question, no data)."""
        await record(
            request, who, action, result.status, question=result.question,
            sql=result.pending_sql or (result.answer.sql if result.answer else ""),
            tables=result.answer.tables_used if result.answer else [],
            rows=len(result.rows), citations=result.answer.citations if result.answer else [],
            cost_usd=result.cost_usd, approval_reasons=result.approval_reasons,
            **({"rows_limited_to": who.rows} if who.rows else {}), **detail,
        )
        log.info(json.dumps({
            "event": action,
            "request_id": request.state.request_id,
            "status": result.status,
            "llm_calls": result.steps,
            "repairs": result.repairs_used,
            "cost_usd": result.cost_usd,
            "ms": round(result.latency_ms, 1),
            "unsupported_numbers": len(result.unsupported_numbers),
            "error": mask_text(result.error or "") or None,  # full error in the log only
        }))

    async def remember(request: Request, who: Identity, result: GraphResult) -> str:
        """Keep the answer for the success metric. Returns its id.

        The rows are compared with the next few minutes' questions, then cleared. They are not
        kept at all for a role that sees personal data."""
        if result.status == "off_topic":
            return ""
        keep = result.status == "ok" and not role_of(request, who).see_personal_data
        turn = await run_in_threadpool(
            runtime_of(request).store.add_turn, actor=who.user, question=result.question,
            status=result.status, sql=result.answer.sql if result.answer else "",
            dialect=result.dialect,
            result={"columns": result.columns, "rows": result.rows,
                    "truncated": result.truncated} if keep and result.columns else None,
            detail={"role": who.role, "route": result.route, "repairs": result.repairs_used,
                    "rows": len(result.rows), "cost_usd": result.cost_usd,
                    "ms": round(result.latency_ms), "error": result.error,
                    "citations": result.answer.citations if result.answer else [],
                    "unsupported_numbers": len(result.unsupported_numbers)},
        )
        return turn.id

    def to_response(request: Request, public_thread: str, result: GraphResult,
                    answer_id: str = "") -> AskResponse:
        """The answer, or the HTTP error of a run without one."""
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
            note=result.note,
            answer_id=answer_id,
        )

    @app.post("/ask", response_model=AskResponse, responses={202: {"model": ApprovalNeeded}})
    async def ask(body: AskRequest, request: Request, who: Identity = Depends(authenticate)):
        runtime = runtime_of(request)
        cap = runtime.monthly_cost_cap
        if cap is not None and await run_in_threadpool(runtime.store.month_cost) >= cap:
            raise HTTPException(429, "This month's budget for the assistant is used up.")
        # Threads are private to their user: the stored id is prefixed with the user's name.
        public_thread = body.thread_id or uuid.uuid4().hex
        thread = f"{who.user}:{public_thread}"
        if body.thread_id and await runtime.agent.is_waiting(thread):
            raise HTTPException(409, "The last question of this conversation is waiting for a "
                                     "reviewer. Start a new conversation or wait.")
        result = await runtime.agent.arun(
            body.question, thread_id=thread, callbacks=runtime.callbacks, role=who.role,
            rows=who.rows,
        )
        await run_in_threadpool(runtime.store.add_usage, who.user, result.cost_usd)
        if result.status == "needs_approval":
            item = await run_in_threadpool(
                runtime.store.request_approval, requester=who.user, role=who.role,
                thread=public_thread, question=body.question, sql=result.pending_sql,
                reasons=result.approval_reasons,
            )
            await record_answer(request, who, "ask", result, approval_id=item["id"])
            waiting = ApprovalNeeded(
                request_id=request.state.request_id, thread_id=public_thread,
                approval_id=item["id"], sql=result.pending_sql, reasons=result.approval_reasons,
            )
            return JSONResponse(waiting.model_dump(), status_code=202)
        await record_answer(request, who, "ask", result)
        return to_response(request, public_thread, result, await remember(request, who, result))

    # ---------------------------------------------------------------- did it help?

    @app.post("/answers/{answer_id}/feedback", status_code=204)
    def feedback(
        answer_id: str, body: Feedback, request: Request, who: Identity = Depends(member)
    ) -> None:
        """Say whether your own answer helped. The last word counts."""
        if not runtime_of(request).store.rate(answer_id, who.user, body.value):
            raise HTTPException(404, "No such answer.")

    @app.get("/quality")
    def quality(
        request: Request,
        days: int = Query(default=30, ge=1, le=366),
        who: Identity = Depends(member),
    ) -> dict:
        """Admins only: what became of the answers, and the latest ones that failed."""
        if not role_of(request, who).admin:
            raise HTTPException(403, "Only an admin can read the quality report.")
        turns = runtime_of(request).store.turns(days)
        failed = [
            {"id": t.id, "at": t.at.isoformat(), "question": t.question, "sql": t.sql,
             "label": name, "status": t.status}
            for t, name in labelled(turns) if name in ("correctness_failure", "trust_failure")
        ]
        failed.sort(key=lambda f: f["at"], reverse=True)
        return {"days": days, **report(turns), "failures": failed[:20]}

    # ---------------------------------------------------------------- approvals

    async def find_approval(request: Request, who: Identity, item_id: str) -> dict:
        """The request, for its owner and for reviewers. Others cannot tell that it exists."""
        item = await run_in_threadpool(runtime_of(request).store.approval, item_id)
        if item is None or not (item["requester"] == who.user or role_of(request, who).approve):
            raise HTTPException(404, "No such approval request.")
        return item

    @app.get("/approvals")
    def list_approvals(
        request: Request,
        status: str | None = Query(default=None, pattern=r"^(pending|approved|rejected|expired)$"),
        who: Identity = Depends(member),
    ) -> list[dict]:
        mine = None if role_of(request, who).approve else who.user
        return runtime_of(request).store.approvals(requester=mine, status=status)

    @app.get("/approvals/{item_id}")
    async def get_approval(
        item_id: str, request: Request, who: Identity = Depends(member)
    ) -> dict:
        """One request. Its requester also gets `result` once it has run."""
        item = await find_approval(request, who, item_id)
        if item["status"] == "approved" and item["requester"] == who.user:
            result = await runtime_of(request).agent.last_result(f"{who.user}:{item['thread']}")
            # a later question in the same conversation has replaced it
            if result is not None and result.question == item["question"] and result.answer:
                item["result"] = to_response(request, item["thread"], result).model_dump()
        return item

    async def decide(request: Request, who: Identity, item_id: str, approved: bool) -> dict:
        runtime = runtime_of(request)
        item = await find_approval(request, who, item_id)
        if not role_of(request, who).approve:
            raise HTTPException(403, "Your role cannot review queries.")
        if item["requester"] == who.user:
            raise HTTPException(403, "Someone else has to review your request.")
        if not await run_in_threadpool(
            runtime.store.decide, item_id, reviewer=who.user, approved=approved
        ):
            raise HTTPException(409, "This request is already decided.")
        await record(request, who, "review", "approved" if approved else "rejected",
                     approval_id=item_id, requester=item["requester"], sql=item["sql"])
        thread = f"{item['requester']}:{item['thread']}"
        before = await runtime.agent.last_result(thread)
        try:
            result = await runtime.agent.resume(
                thread, approved=approved, reviewer=who.user,
                callbacks=runtime.callbacks,
            )
        except LookupError:
            await run_in_threadpool(runtime.store.expire, item_id)
            raise HTTPException(409, "The waiting query is gone. Ask the question again.") from None
        # The question is already counted: add what the second half of the run cost.
        extra = (result.cost_usd or 0.0) - ((before.cost_usd if before else None) or 0.0)
        await run_in_threadpool(runtime.store.add_usage, item["requester"], max(extra, 0.0), 0)
        requester = Identity(item["requester"], item["role"])
        await record_answer(request, requester, "resume", result, approval_id=item_id)
        # The reviewer learns that it ran, not what it returned: that belongs to the requester.
        return {"id": item_id, "status": "approved" if approved else "rejected",
                "run_status": result.status}

    @app.post("/approvals/{item_id}/approve")
    async def approve_query(item_id: str, request: Request, who: Identity = Depends(member)):
        """Reviewers only. Runs exactly the SQL of the request."""
        return await decide(request, who, item_id, True)

    @app.post("/approvals/{item_id}/reject")
    async def reject_query(item_id: str, request: Request, who: Identity = Depends(member)):
        return await decide(request, who, item_id, False)

    @app.get("/audit")
    def audit_log(
        request: Request,
        limit: int = Query(default=100, ge=1, le=1000),
        before: int | None = Query(default=None, ge=1),
        who: Identity = Depends(member),
    ) -> list[dict]:
        """Admins only, newest first."""
        if not role_of(request, who).admin:
            raise HTTPException(403, "Only an admin can read the audit log.")
        return runtime_of(request).store.audit_entries(limit=limit, before=before)

    @app.get("/usage")
    def usage(
        request: Request,
        month: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
        who: Identity = Depends(member),
    ) -> dict:
        """Admins only: questions and model cost per user for one month (default: this one)."""
        if not role_of(request, who).admin:
            raise HTTPException(403, "Only an admin can read the usage.")
        runtime = runtime_of(request)
        users = runtime.store.usage(month)
        return {
            "month": month or datetime.now(UTC).strftime("%Y-%m"),
            "questions": sum(u["questions"] for u in users),
            "cost_usd": round(sum(u["cost_usd"] for u in users), 6),
            "unpriced": sum(u["unpriced"] for u in users),  # questions on a model without a price
            "cap_usd": runtime.monthly_cost_cap,
            "users": [{k: u[k] for k in ("actor", "questions", "cost_usd", "unpriced")}
                      for u in users],
        }

    # ---------------------------------------------------------------- corrections

    def knowledge_of(request: Request) -> KnowledgeStore:
        store = runtime_of(request).knowledge
        if store is None:
            raise HTTPException(404, "The correction memory is turned off on this server.")
        return store

    def require_admin(request: Request, who: Identity) -> None:
        if not role_of(request, who).admin:
            raise HTTPException(403, "Only an admin can approve or reject corrections.")

    @app.post("/corrections", status_code=201)
    def propose_correction(
        body: CorrectionRequest, request: Request, who: Identity = Depends(member)
    ) -> dict:
        """Propose a verified query or a rule. It stays pending until an admin approves it."""
        store = knowledge_of(request)
        try:
            item = store.propose(
                body.kind, author=who.user, question=body.question, sql=body.sql, text=body.text
            )
        except KnowledgeError as exc:
            raise HTTPException(422, str(exc)) from exc
        return item.to_dict()

    @app.get("/corrections")
    def list_corrections(
        request: Request,
        status: str | None = Query(default=None, pattern=r"^(pending|approved|rejected)$"),
        who: Identity = Depends(member),
    ) -> list[dict]:
        return [item.to_dict() for item in knowledge_of(request).list(status)]

    @app.post("/corrections/{item_id}/approve")
    async def approve_correction(
        item_id: int, request: Request, who: Identity = Depends(member)
    ) -> dict:
        """Admin only. A query's SQL must still run against the database (planned, no rows)."""
        store = knowledge_of(request)
        require_admin(request, who)
        item = store.get(item_id)
        if item is None:
            raise HTTPException(404, f"No correction {item_id}.")
        if item.kind == "query" and item.status == "pending":
            output = await runtime_of(request).agent.tools.call(
                "run_sql", {"sql": dry_run_sql(item.sql)}, Caller(who.role, who.rows)
            )
            if not output.get("ok"):
                raise HTTPException(
                    422, f"The SQL does not run: {output.get('error', 'unknown error')}"
                )
        try:
            approved = store.approve(item_id, reviewer=who.user).to_dict()
        except KnowledgeError as exc:
            raise HTTPException(409, str(exc)) from exc
        await record(request, who, "correction", "approved", id=item_id, sql=item.sql,
                     text=item.text)
        return approved

    @app.post("/corrections/{item_id}/reject")
    def reject_correction(
        item_id: int, request: Request, who: Identity = Depends(member)
    ) -> dict:
        """Admin only. Rejecting an approved correction withdraws it from the model."""
        store = knowledge_of(request)
        require_admin(request, who)
        if store.get(item_id) is None:
            raise HTTPException(404, f"No correction {item_id}.")
        try:
            rejected = store.reject(item_id, reviewer=who.user).to_dict()
        except KnowledgeError as exc:
            raise HTTPException(409, str(exc)) from exc
        runtime_of(request).store.audit(
            "correction", actor=who.user, role=who.role, status="rejected",
            request_id=request.state.request_id, detail={"id": item_id},
        )
        return rejected

    return app


app = create_app()
