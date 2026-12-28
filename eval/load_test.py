"""Load test: how the service behaves when many people ask at once.

    python eval/load_test.py --users 1 10 25 50 --seconds 20 --model-latency 0.8

Starts the real API (uvicorn, MCP server subprocess, checkpointer, audit log) with one thing
replaced: the model answers from the gold set after a fixed wait. So the numbers measure this
code, not a provider, and cost nothing. A question makes three model calls; what is above three
waits is the service's own time. Each simulated user asks, reads the answer, and asks again.

The database is whatever the environment says: SQLite by default, Postgres with SQL_DATABASE_URL
and DATABASE_URL. Every answer is checked, so a fast wrong answer counts as an error.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "eval" / "demo_gold.jsonl"
CALLS_PER_QUESTION = 3


def questions(count: int = 10) -> list[dict]:
    """Questions that need no document, so every run makes the same three model calls."""
    items = [json.loads(line) for line in GOLD.read_text("utf-8").splitlines() if line.strip()]
    return [i for i in items if not i.get("needs_doc")][:count]


# ------------------------------------------------------------------ the server


def serve(port: int, latency: float) -> None:
    """The API with a scripted model. Runs in its own process."""
    import uvicorn

    from analyst_agent import models
    from analyst_agent.api import app
    from analyst_agent.llm import tool_turn

    key = "gold_sql_pg" if os.getenv("SQL_DATABASE_URL") else "gold_sql"
    sql = {q["question"]: q.get(key) or q["gold_sql"] for q in questions()}

    class Scripted:
        async def acomplete(self, messages, tools, tool_choice=None):
            await asyncio.sleep(latency)
            name = tools[0]["function"]["name"]
            if name == "route":
                return tool_turn(("route", {"route": "sql"}))
            if name == "write_sql":
                asked = messages[-1]["content"].split("Question: ")[-1].split("\n")[0]
                return tool_turn(("write_sql", {"sql": sql[asked], "tables_used": []}))
            return tool_turn(("final_answer", {"answer": "See the rows."}))

    models.ModelConfig.clients = lambda self, **_: {role: Scripted() for role in models.ROLES}
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(latency: float, folder: str) -> tuple[subprocess.Popen, str]:
    port = free_port()
    env = {**os.environ, "AUTH_DISABLED": "true", "API_KEYS": "", "PUBLIC_DEMO": "false",
           "RATE_LIMIT_PER_MINUTE": "1000000", "DAILY_QUERY_CAP": "1000000", "KNOWLEDGE_PATH": "",
           "DOCS_STORE": "bm25", "APP_DB_PATH": str(Path(folder) / "app.db"),
           "MONTHLY_COST_CAP": "", "LANGFUSE_PUBLIC_KEY": ""}
    with open(Path(folder) / "server.log", "w") as log:
        process = subprocess.Popen(
            [sys.executable, __file__, "--serve", str(port), "--model-latency", str(latency)],
            env=env, stdout=log, stderr=log,
        )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(f"{url}/ready", timeout=2)
            return process, url
        except OSError:
            if process.poll() is not None:
                break
            time.sleep(0.5)
    process.kill()
    log = (Path(folder) / "server.log").read_text()
    raise SystemExit(f"The server did not start:\n{log[-2000:]}")


# ------------------------------------------------------------------ the users


def expected_rows() -> dict[str, int]:
    """Rows each question must return, from the bundled database."""
    from analyst_agent.db import Database

    db = Database(ROOT / "data" / "demo.db")
    return {q["question"]: min(len(db.run_sql(q["gold_sql"])["rows"]), 50) for q in questions()}


async def user(client, number: int, stop: float, expected: dict, times: list, errors: list) -> None:
    asked = list(expected)
    turn = number
    while time.monotonic() < stop:
        question = asked[turn % len(asked)]
        turn += 1
        start = time.monotonic()
        try:
            response = await client.post("/ask", json={"question": question})
            if response.status_code != 200:
                errors.append(f"HTTP {response.status_code}")
            elif len(response.json()["rows"]) != expected[question]:
                errors.append("wrong rows")
            else:
                times.append(time.monotonic() - start)
        except Exception as exc:
            errors.append(type(exc).__name__)


async def measure(url: str, users: int, seconds: float, expected: dict) -> dict:
    import httpx

    times: list[float] = []
    errors: list[str] = []
    limits = httpx.Limits(max_connections=users)
    async with httpx.AsyncClient(base_url=url, timeout=60, limits=limits, trust_env=False) as http:
        start = time.monotonic()
        await asyncio.gather(*(user(http, n, start + seconds, expected, times, errors)
                               for n in range(users)))
        took = time.monotonic() - start
    times.sort()

    def at(share: float) -> float | None:
        return round(times[min(int(share * len(times)), len(times) - 1)], 2) if times else None

    return {"users": users, "answers": len(times), "errors": len(errors),
            "per_second": round(len(times) / took, 1), "p50_s": at(0.5), "p95_s": at(0.95),
            "max_s": at(1.0), "error_kinds": sorted(set(errors))}


def table(rows: list[dict]) -> str:
    lines = ["| Users at once | Answers | Errors | Answers/s | p50 | p95 | Slowest |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['users']} | {r['answers']} | {r['errors']} | {r['per_second']} | "
              f"{r['p50_s']} s | {r['p95_s']} s | {r['max_s']} s |" for r in rows]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--users", type=int, nargs="+", default=[1, 10, 25, 50])
    parser.add_argument("--seconds", type=float, default=20, help="per step")
    parser.add_argument("--model-latency", type=float, default=0.8, help="seconds per model call")
    parser.add_argument("--max-errors", type=int, default=0, help="exit 1 above this")
    parser.add_argument("--out", type=Path, help="also write the results as JSON")
    parser.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve:
        serve(args.serve, args.model_latency)
        return 0
    expected = expected_rows()
    with tempfile.TemporaryDirectory() as folder:
        process, url = start_server(args.model_latency, folder)
        try:
            results = [asyncio.run(measure(url, n, args.seconds, expected)) for n in args.users]
        finally:
            process.terminate()
            process.wait(timeout=20)
    where = "Postgres" if os.getenv("SQL_DATABASE_URL") else "SQLite"
    print(f"{where}, one process, {os.cpu_count()} CPUs, Python {platform.python_version()}. "
          f"Scripted model: {CALLS_PER_QUESTION} calls of {args.model_latency:g} s, so "
          f"{CALLS_PER_QUESTION * args.model_latency:g} s is the least possible.\n")
    print(table(results))
    for r in results:
        if r["error_kinds"]:
            print(f"{r['users']} users: {', '.join(r['error_kinds'])}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    return int(sum(r["errors"] for r in results) > args.max_errors)


if __name__ == "__main__":
    sys.exit(main())
