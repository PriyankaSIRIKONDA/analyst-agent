"""Run the agent on a gold file and save one JSON line per question.

Examples:
    python eval/run_eval.py                      # full agent on the demo questions
    python eval/run_eval.py --no-repair          # ablation: SQL errors are not repaired
    python eval/run_eval.py --no-docs            # ablation: search_docs is disabled
    python eval/run_eval.py --no-last-step-finish  # v0 loop: the last step is not forced
    python eval/run_eval.py --no-answer-rules    # v0 prompt: no answer-shape rules
    python eval/run_eval.py --limit 3            # quick check on the first 3 questions
    python eval/run_eval.py --oracle             # no LLM: the gold SQL is replayed (must be 100%)
    python eval/run_eval.py --engine graph       # the LangGraph engine instead of the v0 loop
    python eval/run_eval.py --gold data/bird/bird150.jsonl --metric bird --min-interval 1.1
    python eval/run_eval.py --pg --oracle        # Postgres (SQL_DATABASE_URL), gold_sql_pg
    python eval/run_eval.py --pg --engine graph --docs-store pgvector   # + pgvector docs
    python eval/run_eval.py --engine graph --knowledge results/knowledge  # + approved corrections

A gold row may carry "db", "docs" and "evidence". "db" and "docs" replace --db and --docs for
that row; "evidence" is appended to the question as a hint unless --no-evidence is given.
With --pg every row runs on Postgres and is scored with "gold_sql_pg" when the row has one
(the SQLite gold SQL otherwise). A row with "needs_doc" records whether the answer cited it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# With `python -I` the script's folder is not on sys.path, so add it before importing score.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

from analyst_agent.agent import MAX_REPAIRS, MAX_STEPS, Agent  # noqa: E402
from analyst_agent.db import DEFAULT_TIMEOUT_S  # noqa: E402
from analyst_agent.graph import GraphAgent, GraphLimits  # noqa: E402
from analyst_agent.knowledge import KnowledgeStore  # noqa: E402
from analyst_agent.llm import FakeLLM, LiteLLMClient, tool_turn  # noqa: E402
from analyst_agent.mcp_tools import MCPTools  # noqa: E402
from analyst_agent.models import ModelConfig  # noqa: E402
from analyst_agent.pg_db import open_database  # noqa: E402
from analyst_agent.tools import DocsIndex, ToolBox  # noqa: E402
from score import execution_match  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_gold(path: Path, limit: int | None = None) -> list[dict]:
    """Read a JSONL gold file: one {"id", "question", "gold_sql", ...} object per line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return rows[:limit] if limit else rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--gold", type=Path, default=ROOT / "eval" / "demo_gold.jsonl")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "demo.db")
    parser.add_argument("--docs", type=Path, default=ROOT / "data" / "docs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=None, help="Output file (default: run_<stamp>)")
    parser.add_argument("--model", default=None, help="Default: MODEL from .env")
    parser.add_argument("--engine", choices=["loop", "graph"], default="loop",
                        help="loop: the v0 tool loop (agent.py); graph: the LangGraph engine")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N questions")
    parser.add_argument("--no-repair", action="store_true", help="Disable the SQL repair loop")
    parser.add_argument("--no-docs", action="store_true", help="Disable the search_docs tool")
    parser.add_argument("--no-evidence", action="store_true", help="Do not add the evidence hint")
    parser.add_argument("--metric", choices=["strict", "bird"], default="strict")
    parser.add_argument("--sql-timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--no-last-step-finish", action="store_true",
                        help="v0 behaviour: do not force final_answer on the last step")
    parser.add_argument("--no-answer-rules", action="store_true",
                        help="v0 prompt: leave out the answer-shape rules")
    parser.add_argument("--min-interval", type=float, default=0.0,
                        help="Seconds between LLM calls (60 / your requests-per-minute limit)")
    parser.add_argument("--oracle", action="store_true",
                        help="No LLM: replay the gold SQL through the real tools and scorer")
    parser.add_argument("--resume", action="store_true",
                        help="Continue the run in --out: keep finished rows, redo model errors")
    parser.add_argument("--pg", action="store_true",
                        help="Run on Postgres: the SELECT-only role in SQL_DATABASE_URL")
    parser.add_argument("--docs-store", choices=["bm25", "pgvector"], default="bm25",
                        help="pgvector: search rag.chunks (RAG_DATABASE_URL, EMBED_MODEL)")
    parser.add_argument("--knowledge", type=Path, default=None,
                        help="Folder of approved corrections from make_corrections.py "
                             "(<db_id>.db per database, default.db otherwise). Graph engine only")
    parser.add_argument("--stop-after-errors", type=int, default=3,
                        help="Stop after this many model errors in a row (0: never stop)")
    return parser.parse_args(argv)


# ------------------------------------------------------------------ small helpers


def git_short_hash() -> str | None:
    """Short hash of the current commit, or None if git is missing or this is not a repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def question_text(item: dict, use_evidence: bool = True) -> str:
    """The text given to the agent: the question, plus the evidence as a hint if there is any."""
    evidence = (item.get("evidence") or "").strip()
    if use_evidence and evidence:
        return item["question"] + "\n\nHint: " + evidence
    return item["question"]


class Resources:
    """Opens each database and docs store once. A gold row can point to its own db and docs.

    `pg_url` (a SELECT-only Postgres URL) replaces every row's SQLite file; `docs_store` given
    as an object (a PgVectorStore) replaces every row's docs file.
    """

    def __init__(self, default_db: Path, default_docs: Path, use_docs: bool = True,
                 pg_url: str | None = None, docs_store=None, knowledge_dir: Path | None = None):
        self.default_db = default_db
        self.knowledge_dir = knowledge_dir
        self._knowledge: dict[str, KnowledgeStore | None] = {}
        self.default_docs = default_docs
        self.use_docs = use_docs
        self.pg_url = pg_url
        self.docs_store = docs_store
        self._dbs: dict[str, object] = {}
        self._docs: dict[str, DocsIndex] = {}

    def database(self, item: dict):
        target = self.pg_url or str(item.get("db") or self.default_db)
        if target not in self._dbs:
            self._dbs[target] = open_database(target)
        return self._dbs[target]

    def docs(self, item: dict):
        if not self.use_docs:
            return None
        if self.docs_store is not None:
            return self.docs_store
        path = str(item.get("docs") or self.default_docs)
        if path not in self._docs:
            self._docs[path] = DocsIndex.from_file(path)
        return self._docs[path]


    def knowledge(self, item: dict) -> KnowledgeStore | None:
        """The corrections for the row's database: a correction never crosses databases."""
        if self.knowledge_dir is None:
            return None
        name = knowledge_file_name(item)
        if name not in self._knowledge:
            path = self.knowledge_dir / name
            self._knowledge[name] = KnowledgeStore(path) if path.exists() else None
        return self._knowledge[name]


def knowledge_file_name(item: dict) -> str:
    return f"{item.get('db_id') or 'default'}.db"


def gold_sql_for(item: dict, db) -> str:
    """The gold SQL in the database's dialect."""
    if getattr(db, "dialect", "sqlite") == "postgres" and item.get("gold_sql_pg"):
        return item["gold_sql_pg"]
    return item["gold_sql"]


def oracle_llm(gold_sql: str) -> FakeLLM:
    """A scripted model: run the gold SQL, then give it as the final answer."""
    return FakeLLM([
        tool_turn(("run_sql", {"sql": gold_sql})),
        tool_turn(("final_answer", {"answer": "oracle", "sql": gold_sql, "tables_used": []})),
    ])


def oracle_graph_llms(gold_sql: str) -> dict:
    """Scripted models for the graph: route to SQL, write the gold SQL, answer 'oracle'."""
    return {
        "router": FakeLLM([tool_turn(("route", {"route": "sql"}))]),
        "sql_writer": FakeLLM([tool_turn(("write_sql", {"sql": gold_sql, "tables_used": []}))]),
        "explainer": FakeLLM([tool_turn(("final_answer", {"answer": "oracle"}))]),
        # a weak docs search asks for a better query: the oracle repeats the question
        "rewriter": FakeLLM([tool_turn(("search_query", {"query": ""}))]),
    }


def build_config(args: argparse.Namespace, model: str) -> dict:
    """Settings recorded in every row, so a run file explains itself."""
    return {
        "engine": args.engine,
        "model": model,
        "use_docs": not args.no_docs,
        "use_repair": not args.no_repair,
        "use_evidence": not args.no_evidence,
        "metric": args.metric,
        "max_steps": args.max_steps,
        "last_step_finish": not args.no_last_step_finish,
        "answer_rules": not args.no_answer_rules,
        "sql_timeout": args.sql_timeout,
        "gold": args.gold.name,
        "database": "postgres" if args.pg else "sqlite",
        "docs_store": args.docs_store,
        "knowledge": args.knowledge.name if args.knowledge else None,
        "git_commit": git_short_hash(),
    }


def run_question(
    item: dict, args: argparse.Namespace, resources: Resources, llm, config: dict
) -> dict:
    """Run the agent on one gold row, score it, and return the output row.

    `llm` is None in oracle mode: a scripted model is made for the row.
    """
    db = resources.database(item)
    gold_sql = gold_sql_for(item, db)
    if args.engine == "graph":
        result = run_graph_question(item, args, resources, llm, gold_sql)
    else:
        result = run_loop_question(item, args, resources, llm, gold_sql)
    pred_sql = result.answer.sql if result.answer else None
    score = execution_match(db, gold_sql, pred_sql, metric=args.metric)
    if item.get("needs_doc"):
        cited = result.answer.citations if result.answer else []
        score["doc_cited"] = item["needs_doc"] in cited
    return {
        **result.to_dict(),
        "id": item["id"],
        "difficulty": item.get("difficulty"),
        "db_id": item.get("db_id"),
        "question": item["question"],  # the original text, without the hint
        "gold_sql": gold_sql,
        "config": config,
        **score,
    }


def run_graph_question(item: dict, args: argparse.Namespace, resources: Resources, llms,
                       gold_sql: str):
    """The LangGraph engine, reaching the database through the MCP server (in process)."""
    db = resources.database(item)
    docs = resources.docs(item)
    limits = GraphLimits(max_repairs=0 if args.no_repair else MAX_REPAIRS)
    question = question_text(item, use_evidence=not args.no_evidence)

    async def go():
        async with MCPTools.in_process(db, docs, args.sql_timeout) as tools:
            agent = GraphAgent(llms or oracle_graph_llms(gold_sql), tools, limits=limits,
                               knowledge=resources.knowledge(item))
            return await agent.arun(question)

    return asyncio.run(go())


def run_loop_question(item: dict, args: argparse.Namespace, resources: Resources, llm,
                      gold_sql: str):
    """The v0 tool loop (agent.py), calling the tools directly."""
    db = resources.database(item)
    toolbox = ToolBox(db, resources.docs(item), sql_timeout_s=args.sql_timeout)
    agent = Agent(
        llm if llm is not None else oracle_llm(gold_sql),
        toolbox,
        max_steps=args.max_steps,
        max_repairs=0 if args.no_repair else MAX_REPAIRS,
        finish_on_last_step=not args.no_last_step_finish,
        answer_rules=not args.no_answer_rules,
    )
    return agent.run(question_text(item, use_evidence=not args.no_evidence))


def output_path(args: argparse.Namespace) -> Path:
    if args.out is not None:
        return args.out
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return args.out_dir / f"run_{stamp}.jsonl"


class StoppedEarly(RuntimeError):
    """The run stopped because the model kept failing (for example, a daily quota)."""


# Settings that must match to continue a run file (the git commit may differ).
RESUME_KEYS = (
    "engine", "model", "use_docs", "use_repair", "use_evidence", "metric", "max_steps",
    "last_step_finish", "answer_rules", "sql_timeout", "gold", "database", "docs_store",
    "knowledge",
)
# Values of settings added later, for run files written before they existed.
RESUME_DEFAULTS = {"engine": "loop", "database": "sqlite", "docs_store": "bm25", "knowledge": None}


def finished_rows(out_path: Path, config: dict) -> list[dict]:
    """Rows of an earlier run to keep when resuming: every row except model errors.

    Refuses a file written with other settings, because one run file holds one configuration.
    """
    if not out_path.exists():
        return []
    lines = out_path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    wanted = {k: config.get(k) for k in RESUME_KEYS}
    for row in rows:
        # run files written before the graph engine existed have no "engine": they are "loop"
        found = {k: row["config"].get(k, RESUME_DEFAULTS.get(k)) for k in RESUME_KEYS}
        if found != wanted:
            raise SystemExit(f"Cannot resume {out_path}: it has other settings ({found}).")
    return [row for row in rows if row["status"] != "llm_error"]


def run_all(args: argparse.Namespace) -> Path:
    """Run every question, write the JSONL file, and return its path.

    With --resume, rows already in --out are kept (model errors are redone) and only the
    missing questions run. After --stop-after-errors model errors in a row it raises
    StoppedEarly; the file then holds every row written so far.
    """
    if args.resume and args.out is None:
        raise SystemExit("--resume needs --out (the run file to continue).")
    if args.knowledge is not None and args.engine != "graph":
        raise SystemExit("--knowledge needs --engine graph (the v0 loop has no corrections).")
    if args.knowledge is not None and not args.knowledge.is_dir():
        raise SystemExit(f"--knowledge {args.knowledge}: no such folder (make_corrections.py).")
    if args.oracle:
        llm, model = None, "oracle"
    elif args.engine == "graph":
        models = ModelConfig.from_env(args.model)
        llm, model = models.clients(min_interval_s=args.min_interval), models.sql_writer
    else:
        llm = LiteLLMClient(model=args.model, min_interval_s=args.min_interval)
        model = llm.model
    config = build_config(args, model)
    pg_url = None
    if args.pg:
        pg_url = os.getenv("SQL_DATABASE_URL")
        if not pg_url:
            raise SystemExit("--pg needs SQL_DATABASE_URL (the SELECT-only role, see pg_setup.py)")
    docs_store = None
    if args.docs_store == "pgvector" and not args.no_docs:
        from analyst_agent.rag import PgVectorStore, embedder_from_env

        if not os.getenv("RAG_DATABASE_URL"):
            raise SystemExit("--docs-store pgvector needs RAG_DATABASE_URL")
        docs_store = PgVectorStore(os.environ["RAG_DATABASE_URL"], embedder_from_env())
    resources = Resources(args.db, args.docs, use_docs=not args.no_docs, pg_url=pg_url,
                          docs_store=docs_store, knowledge_dir=args.knowledge)
    questions = load_gold(args.gold, args.limit)

    out_path = output_path(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = finished_rows(out_path, config) if args.resume else []
    done = {row["id"] for row in kept}
    todo = [item for item in questions if item["id"] not in done]
    if args.resume:
        print(f"Resuming {out_path}: {len(done)} done, {len(todo)} to run.")

    errors_in_a_row = 0
    with out_path.open("w", encoding="utf-8") as out:
        for row in kept:
            out.write(json.dumps(row) + "\n")
        for i, item in enumerate(todo, start=1):
            row = run_question(item, args, resources, llm, config)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"[{i}/{len(todo)}] {item['id']} correct={row['correct']} "
                  f"status={row['status']} steps={row['steps']}")
            errors_in_a_row = errors_in_a_row + 1 if row["status"] == "llm_error" else 0
            if args.stop_after_errors and errors_in_a_row >= args.stop_after_errors:
                raise StoppedEarly(out_path)
    return out_path


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.oracle:
        load_dotenv(ROOT / ".env")
    try:
        out_path = run_all(args)
    except StoppedEarly as stop:
        print(f"Stopped: {args.stop_after_errors} model errors in a row (often a daily quota).")
        print(f"Finished rows are kept. To continue later, rerun the same command with "
              f"--out {stop} --resume")
        sys.exit(2)
    print(f"Wrote {out_path}")
    print(f"Next: python eval/analyze.py {out_path}")


if __name__ == "__main__":
    main()
