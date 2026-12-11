"""Benchmark kit: measure the agent on a client's own database and questions.

Day 1 of an accuracy engagement: the client gives 30 to 50 real questions with the SQL their
analysts trust, and gets a one-page report of how often the agent answers them right, where
it fails, and what each answer costs.

1. check: read the client's spreadsheet and test every expected query against their
   database. Nothing runs on the model until every row is usable.

       python eval/benchmark.py check questions.csv --db client.db --out benchmark/gold.jsonl

   The CSV needs the columns question and sql (also accepted: expected_sql, gold_sql), and may
   have id and category. With --pg the queries run on Postgres (SQL_DATABASE_URL) instead.

2. run: ask the agent every question and score each answer by running both queries.

       python eval/benchmark.py run benchmark/gold.jsonl --db client.db \\
           --out benchmark/run_before.jsonl

   The client's documents (--docs) and approved corrections (--knowledge) are optional. The
   demo shop's documents are never used for a client.

3. report: one run, or a before and an after run, as report.md and a printable report.html.

       python eval/benchmark.py report benchmark/run_before.jsonl --client "Acme" \\
           --out benchmark/report

The report speaks of "the assistant" and never names the model or the vendor behind it.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import os  # noqa: E402

import numpy as np  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from analyst_agent.db import SqlRejected, check_read_only_sql  # noqa: E402
from analyst_agent.pg_db import open_database  # noqa: E402
from analyze import bootstrap_ci, load_run, pair_runs, paired_bootstrap_diff  # noqa: E402
from score import SCORING_ROW_LIMIT, SCORING_TIMEOUT_S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUESTION_COLUMNS = ("question",)
SQL_COLUMNS = ("sql", "expected_sql", "gold_sql")

# ------------------------------------------------------------------------------ check


@dataclass
class CheckResult:
    rows: list[dict] = field(default_factory=list)  # gold rows, ready for run_eval
    errors: list[str] = field(default_factory=list)  # must be fixed before a run
    warnings: list[str] = field(default_factory=list)  # worth a look, do not block


def _column(header: dict[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in header:
            return header[name]
    return None


def check_questions(csv_path: Path, db) -> CheckResult:
    """Read the client's CSV and run every expected query once on `db`."""
    result = CheckResult()
    with csv_path.open(encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel's BOM
        reader = csv.DictReader(f)
        header = {name.strip().lower(): name for name in reader.fieldnames or []}
        q_col, sql_col = _column(header, QUESTION_COLUMNS), _column(header, SQL_COLUMNS)
        if q_col is None or sql_col is None:
            result.errors.append(
                "The file needs a 'question' column and a 'sql' column "
                f"(found: {', '.join(reader.fieldnames or []) or 'nothing'})."
            )
            return result
        id_col, cat_col = header.get("id"), header.get("category")
        records = list(reader)

    seen_questions: dict[str, str] = {}
    seen_ids: set[str] = set()
    for n, record in enumerate(records, start=1):
        line = n + 1  # the header is line 1
        question = (record.get(q_col) or "").strip()
        sql = (record.get(sql_col) or "").strip()
        qid = (record.get(id_col) or "").strip() if id_col else ""
        qid = qid or f"q{n:03d}"
        category = (record.get(cat_col) or "").strip() if cat_col else ""
        where = f"Line {line} ({qid})"
        if not question and not sql:
            continue  # an empty spreadsheet row
        if not question or not sql:
            result.errors.append(f"{where}: needs both a question and its SQL.")
            continue
        if qid in seen_ids:
            result.errors.append(f"{where}: the id {qid} is used twice.")
            continue
        key = " ".join(question.lower().split())
        if key in seen_questions:
            result.errors.append(f"{where}: same question as {seen_questions[key]}.")
            continue
        try:
            sql = check_read_only_sql(sql)
        except SqlRejected as exc:
            result.errors.append(f"{where}: {exc}")
            continue
        output = db.run_sql(sql, limit=SCORING_ROW_LIMIT, timeout_s=SCORING_TIMEOUT_S)
        if not output.get("ok"):
            result.errors.append(f"{where}: the SQL fails: {output.get('error')}")
            continue
        if not output.get("rows"):
            result.warnings.append(
                f"{where}: the SQL returns no rows, so any answer that returns no rows "
                "counts as right. Is that the expected answer?"
            )
        elif output.get("truncated"):
            result.warnings.append(
                f"{where}: the SQL returns more than {SCORING_ROW_LIMIT} rows; only the first "
                "ones are compared."
            )
        seen_ids.add(qid)
        seen_questions[key] = qid
        result.rows.append({
            "id": qid,
            "question": question,
            "gold_sql": sql,
            "category": category,
            # run_eval and analyze group by "difficulty": the category plays that part here
            "difficulty": category or None,
        })
    if not result.rows and not result.errors:
        result.errors.append("The file has no questions.")
    return result


def cmd_check(args: argparse.Namespace) -> int:
    target = os.getenv("SQL_DATABASE_URL") if args.pg else str(args.db)
    if not target:
        raise SystemExit("--pg needs SQL_DATABASE_URL (the SELECT-only role).")
    result = check_questions(args.questions, open_database(target))
    for warning in result.warnings:
        print(f"warning: {warning}")
    for error in result.errors:
        print(f"error: {error}")
    if result.errors:
        print(f"{len(result.errors)} rows to fix before a run; nothing was written.")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in result.rows), encoding="utf-8")
    categories = Counter(r["category"] or "(none)" for r in result.rows)
    print(f"{len(result.rows)} questions ready, {len(result.warnings)} warnings. "
          f"Categories: {', '.join(f'{c} {n}' for c, n in sorted(categories.items()))}")
    print(f"Wrote {args.out}")
    return 0


# -------------------------------------------------------------------------------- run


def run_argv(args: argparse.Namespace) -> list[str]:
    """The run_eval.py arguments for a client benchmark (graph engine, the client's data)."""
    argv = ["--engine", "graph", "--gold", str(args.gold), "--db", str(args.db),
            "--metric", args.metric, "--out", str(args.out)]
    argv += ["--docs", str(args.docs)] if args.docs else ["--no-docs"]
    if args.knowledge:
        argv += ["--knowledge", str(args.knowledge)]
    if args.pg:
        argv.append("--pg")
    if args.oracle:
        argv.append("--oracle")
    if args.model:
        argv += ["--model", args.model]
    if args.min_interval:
        argv += ["--min-interval", str(args.min_interval)]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    if args.resume:
        argv.append("--resume")
    return argv


def cmd_run(args: argparse.Namespace) -> int:
    import run_eval

    if not args.oracle:
        load_dotenv(ROOT / ".env")
    try:
        out = run_eval.run_all(run_eval.parse_args(run_argv(args)))
    except run_eval.StoppedEarly as stop:
        print(f"Stopped after repeated model errors. Continue later with the same command "
              f"and --resume (file: {stop}).")
        return 2
    print(f"Wrote {out}")
    print(f"Next: python eval/benchmark.py report {out}")
    return 0


# ----------------------------------------------------------------------------- report

PROBLEMS = {
    "result_mismatch": "Ran, but gave a different result",
    "pred_sql_error": "Wrote a query that does not run",
    "no_sql": "Gave no query",
    "service_error": "Model service error (not counted as the assistant's mistake)",
}


def problem_of(row: dict) -> str:
    if row.get("status") == "llm_error":
        return "service_error"
    reason = str(row.get("reason", "")).split(":")[0]
    return reason if reason in PROBLEMS else "no_sql"


def answered_sql(row: dict) -> str:
    answer = row.get("answer") or {}
    return answer.get("sql") or ""


@dataclass
class RunSummary:
    label: str
    n: int
    correct: int
    accuracy: float
    ci_low: float
    ci_high: float
    by_category: list[tuple[str, int, int]]  # (category, questions, right)
    problems: dict[str, int]
    latency_median_s: float
    latency_p95_s: float
    cost_per_question: float | None


def summarise_run(label: str, rows: list[dict]) -> RunSummary:
    flags = np.array([1.0 if r["correct"] else 0.0 for r in rows])
    accuracy, low, high = bootstrap_ci(flags)
    groups: dict[str, list[bool]] = {}
    for r in rows:
        groups.setdefault(r.get("category") or r.get("difficulty") or "All questions",
                          []).append(bool(r["correct"]))
    problems = Counter(problem_of(r) for r in rows if not r["correct"])
    latency = np.array([r.get("latency_ms", 0.0) for r in rows]) / 1000
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    return RunSummary(
        label=label,
        n=len(rows),
        correct=int(flags.sum()),
        accuracy=accuracy,
        ci_low=low,
        ci_high=high,
        by_category=[(c, len(v), sum(v)) for c, v in sorted(groups.items())],
        problems={k: problems.get(k, 0) for k in PROBLEMS},
        latency_median_s=float(np.median(latency)),
        latency_p95_s=float(np.percentile(latency, 95)),
        cost_per_question=float(np.mean(costs)) if len(costs) == len(rows) else None,
    )


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


@dataclass
class Report:
    client: str
    when: str
    runs: list[RunSummary]
    held_out: int | None  # questions compared, when some were left out (corrected ones)
    change: tuple[float, float, float] | None  # after minus before, with its 95% CI
    fixed: list[str]
    broke: list[str]
    wrong: list[dict]  # the last run's wrong answers


def build_report(runs: list[list[dict]], client: str, exclude: set[str],
                 when: str | None = None) -> Report:
    if not 1 <= len(runs) <= 2:
        raise ValueError("Pass one run, or a before and an after run.")
    runs = [[r for r in rows if r["id"] not in exclude] for rows in runs]
    labels = ["Result"] if len(runs) == 1 else ["Before", "After"]
    change, fixed, broke = None, [], []
    if len(runs) == 2:
        ids, a, b = pair_runs(runs[0], runs[1])
        change = paired_bootstrap_diff(a, b)
        fixed = [i for i, x, y in zip(ids, a, b, strict=True) if y > x]
        broke = [i for i, x, y in zip(ids, a, b, strict=True) if y < x]
    last = runs[-1]
    wrong = [
        {
            "id": r["id"],
            "question": r["question"],
            "category": r.get("category") or r.get("difficulty") or "",
            "problem": PROBLEMS[problem_of(r)],
            "answered_sql": answered_sql(r),
            "expected_sql": r.get("gold_sql", ""),
        }
        for r in last if not r["correct"]
    ]
    return Report(
        client=client,
        when=when or date.today().isoformat(),
        runs=[summarise_run(label, rows) for label, rows in zip(labels, runs, strict=True)],
        held_out=len(runs[0]) if exclude else None,
        change=change,
        fixed=fixed,
        broke=broke,
        wrong=wrong,
    )


def headline(report: Report) -> str:
    last = report.runs[-1]
    text = (f"The assistant answered {last.correct} of {last.n} questions correctly "
            f"({pct(last.accuracy)}; 95% range {pct(last.ci_low)} to {pct(last.ci_high)}).")
    if report.change is not None:
        diff, low, high = report.change
        before = report.runs[0]
        sure = ("a real gain" if low > 0 else "a real drop" if high < 0
                else "not yet distinguishable from chance on this many questions")
        text = (f"Accuracy went from {pct(before.accuracy)} to {pct(last.accuracy)} "
                f"({100 * diff:+.0f} points, 95% range {100 * low:+.0f} to {100 * high:+.0f}: "
                f"{sure}). {text}")
    return text


def column_title(report: Report, run: RunSummary) -> str:
    return "Right" if len(report.runs) == 1 else f"{run.label} right"


def render_markdown(report: Report) -> str:
    lines = [f"# Accuracy report: {report.client}", "",
             f"{report.when}. Questions and expected answers supplied by {report.client}; "
             "every answer is scored by running both queries on the same data.", "",
             headline(report), ""]
    if report.held_out is not None:
        lines += [f"Compared on {report.held_out} questions that were not corrected, so the "
                  "gain is what carries over to new questions.", ""]
    lines += ["## By category", "", "| Category | Questions | "
              + " | ".join(column_title(report, r) for r in report.runs) + " |",
              "|---|---|" + "---|" * len(report.runs)]
    per_run = [dict((c, (n, k)) for c, n, k in r.by_category) for r in report.runs]
    for category, n, _ in report.runs[0].by_category:
        cells = [f"{per_run[i][category][1]} ({pct(per_run[i][category][1] / n)})"
                 for i in range(len(report.runs))]
        lines.append(f"| {category} | {n} | " + " | ".join(cells) + " |")
    last = report.runs[-1]
    lines += ["", "## What went wrong", ""]
    if not report.wrong:
        lines.append("Every question was answered correctly.")
    for key, label in PROBLEMS.items():
        if last.problems.get(key):
            lines.append(f"- {label}: {last.problems[key]}")
    if report.change is not None:
        lines += ["", f"Fixed between the two runs: {len(report.fixed)}. "
                  f"Newly wrong: {len(report.broke)}."]
    cost = (f", about {last.cost_per_question * 1000:.2f} USD per 1,000 questions"
            if last.cost_per_question is not None else "")
    lines += ["", "## Speed and cost", "",
              f"Median answer time {last.latency_median_s:.1f} s, slowest 5% over "
              f"{last.latency_p95_s:.1f} s{cost}."]
    if report.wrong:
        lines += ["", "## Questions answered wrong", "", "| Id | Question | Category | Problem |",
                  "|---|---|---|---|"]
        for w in report.wrong:
            question = w["question"].replace("|", "/")
            lines.append(f"| {w['id']} | {question} | {w['category']} | {w['problem']} |")
        lines += ["", "## Next step", "",
                  "Each wrong answer above can be fixed once with the query your analysts "
                  "trust. Fixes are approved by your team before the assistant uses them, "
                  "and a second run on questions that were not fixed measures what carries "
                  "over.", "", "## Appendix: queries", ""]
        for w in report.wrong:
            lines += [f"**{w['id']}**: {w['question']}", "", "Assistant:", "", "```sql",
                      w["answered_sql"] or "(none)", "```", "", "Expected:", "", "```sql",
                      w["expected_sql"], "```", ""]
    return "\n".join(lines).rstrip() + "\n"


CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#1d1d1f;
max-width:820px;margin:2rem auto;padding:0 1rem;line-height:1.45}
h1{font-size:1.6rem;margin-bottom:.2rem}h2{font-size:1.1rem;margin-top:1.6rem}
.meta{color:#555}.big{font-size:2.6rem;font-weight:700;margin:.6rem 0 0}
.lead{font-size:1.05rem}table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{border-bottom:1px solid #ddd;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f4f4f6}pre{background:#f6f6f8;padding:.5rem;white-space:pre-wrap;font-size:.82rem}
.appendix{page-break-before:always}@media print{body{margin:0}}
"""


def render_html(report: Report) -> str:
    e = html.escape
    last = report.runs[-1]
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Accuracy report: {e(report.client)}</title><style>{CSS}</style></head><body>",
        f"<h1>Accuracy report: {e(report.client)}</h1>",
        f"<p class='meta'>{e(report.when)}. Questions and expected answers supplied by "
        f"{e(report.client)}; every answer is scored by running both queries on the same "
        "data.</p>",
        f"<p class='big'>{pct(last.accuracy)}</p>",
        f"<p class='lead'>{e(headline(report))}</p>",
    ]
    if report.held_out is not None:
        parts.append(f"<p>Compared on {report.held_out} questions that were not corrected, so "
                     "the gain is what carries over to new questions.</p>")
    parts.append("<h2>By category</h2><table><tr><th>Category</th><th>Questions</th>"
                 + "".join(f"<th>{e(column_title(report, r))}</th>" for r in report.runs)
                 + "</tr>")
    per_run = [dict((c, (n, k)) for c, n, k in r.by_category) for r in report.runs]
    for category, n, _ in report.runs[0].by_category:
        cells = "".join(f"<td>{per_run[i][category][1]} ({pct(per_run[i][category][1] / n)})"
                        "</td>" for i in range(len(report.runs)))
        parts.append(f"<tr><td>{e(category)}</td><td>{n}</td>{cells}</tr>")
    parts.append("</table><h2>What went wrong</h2>")
    if not report.wrong:
        parts.append("<p>Every question was answered correctly.</p>")
    items = [f"<li>{e(label)}: {last.problems[key]}</li>"
             for key, label in PROBLEMS.items() if last.problems.get(key)]
    if items:
        parts.append("<ul>" + "".join(items) + "</ul>")
    if report.change is not None:
        parts.append(f"<p>Fixed between the two runs: {len(report.fixed)}. "
                     f"Newly wrong: {len(report.broke)}.</p>")
    cost = (f", about {last.cost_per_question * 1000:.2f} USD per 1,000 questions"
            if last.cost_per_question is not None else "")
    parts.append(f"<h2>Speed and cost</h2><p>Median answer time {last.latency_median_s:.1f} s, "
                 f"slowest 5% over {last.latency_p95_s:.1f} s{cost}.</p>")
    if report.wrong:
        parts.append("<h2>Questions answered wrong</h2><table><tr><th>Id</th><th>Question</th>"
                     "<th>Category</th><th>Problem</th></tr>")
        for w in report.wrong:
            parts.append(f"<tr><td>{e(w['id'])}</td><td>{e(w['question'])}</td>"
                         f"<td>{e(w['category'])}</td><td>{e(w['problem'])}</td></tr>")
        parts.append(
            "</table><h2>Next step</h2><p>Each wrong answer above can be fixed once with the "
            "query your analysts trust. Fixes are approved by your team before the assistant "
            "uses them, and a second run on questions that were not fixed measures what "
            "carries over.</p><div class='appendix'><h2>Appendix: queries</h2>"
        )
        for w in report.wrong:
            parts.append(
                f"<p><b>{e(w['id'])}</b>: {e(w['question'])}</p><p>Assistant:</p>"
                f"<pre>{e(w['answered_sql'] or '(none)')}</pre><p>Expected:</p>"
                f"<pre>{e(w['expected_sql'])}</pre>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


def cmd_report(args: argparse.Namespace) -> int:
    if len(args.runs) > 2:
        raise SystemExit("Pass one run, or a before and an after run.")
    exclude = set(args.exclude)
    if args.exclude_file:
        exclude |= set(args.exclude_file.read_text(encoding="utf-8").split())
    try:
        report = build_report([load_run(p) for p in args.runs], args.client, exclude)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    errors = report.runs[-1].problems.get("service_error", 0)
    if errors:
        print(f"warning: {errors} answers failed on a model service error. Rerun the run "
              "with --resume before sending this report.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    (args.out / "report.html").write_text(render_html(report), encoding="utf-8")
    print(headline(report))
    print(f"Wrote {args.out / 'report.md'} and {args.out / 'report.html'}")
    return 0


# ------------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Test the client's questions and expected SQL")
    check.add_argument("questions", type=Path, help="CSV: question, sql, [id], [category]")
    check.add_argument("--db", type=Path, default=ROOT / "data" / "demo.db")
    check.add_argument("--pg", action="store_true", help="Use SQL_DATABASE_URL (Postgres)")
    check.add_argument("--out", type=Path, default=ROOT / "benchmark" / "gold.jsonl")

    run = sub.add_parser("run", help="Ask the agent every checked question and score it")
    run.add_argument("gold", type=Path, help="The gold.jsonl written by check")
    run.add_argument("--db", type=Path, default=ROOT / "data" / "demo.db")
    run.add_argument("--pg", action="store_true", help="Use SQL_DATABASE_URL (Postgres)")
    run.add_argument("--docs", type=Path, default=None, help="The client's documents (optional)")
    run.add_argument("--knowledge", type=Path, default=None, help="Approved corrections folder")
    run.add_argument("--metric", choices=["strict", "bird"], default="strict")
    run.add_argument("--out", type=Path, default=ROOT / "benchmark" / "run.jsonl")
    run.add_argument("--model", default=None)
    run.add_argument("--min-interval", type=float, default=0.0)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--oracle", action="store_true", help="No model: replay the expected SQL")

    report = sub.add_parser("report", help="Write report.md and report.html")
    report.add_argument("runs", nargs="+", type=Path, help="One run, or before and after")
    report.add_argument("--client", default="Your company")
    report.add_argument("--exclude", nargs="+", default=[], metavar="ID",
                        help="Leave these questions out (the ones that were corrected)")
    report.add_argument("--exclude-file", type=Path, default=None,
                        help="Ids to leave out, one per line (make_corrections' fix_ids.txt)")
    report.add_argument("--out", type=Path, default=ROOT / "benchmark" / "report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {"check": cmd_check, "run": cmd_run, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
