"""Score saved BIRD runs again with corrected gold queries. No model is called.

A published audit found annotation errors in more than half of BIRD Mini-Dev (Jin et al., VLDB
2026). Its authors released corrected gold SQL (CC BY-SA 4.0):
https://github.com/uiuc-kang-lab/text_to_sql_benchmarks, data/arcwise_plat_sql_only_with_diff.json

Usage:
    python eval/rescore_bird.py results/bird_heldout_graph.jsonl --corrected <that file> \
        --original <mini_dev_sqlite.json> --db-dir <dev_databases> --out report.md

Rules, fixed before the first rescoring:
- the same questions, the same saved SQL and the same metric as the original score;
- the original gold query is run again too, to check that it gives back the saved score;
- where the key did not change, the saved score stays. A few questions ask for an age "today", so
  their answer moves with the calendar and only the score of that day is fair;
- a corrected query that does not run is not used: the original one stays, and it is counted;
- the corrected file also rewords some questions and hints. The agent answered the original words,
  so the score is given for all questions and for those whose question and hint did not change.

The report holds totals only. It never says which questions are wrong.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyst_agent.db import Database  # noqa: E402
from analyze import (  # noqa: E402
    bootstrap_ci,
    load_run,
    paired_bootstrap_diff,
    pct,
    prepare_run,
)
from score import execution_match  # noqa: E402


def plain(text: str | None) -> str:
    """Text without differences in spacing or a final semicolon."""
    return " ".join((text or "").split()).rstrip("; ")


def plan(row: dict, original: dict, corrected: dict) -> dict:
    """What to run for one saved answer."""
    same_sql = plain(original["SQL"]) == plain(corrected["SQL"])
    return {
        "id": row["id"],
        "db_id": row["db_id"],
        "pred": (row.get("answer") or {}).get("sql"),
        "gold": row["gold_sql"],
        "new_gold": row["gold_sql"] if same_sql else corrected["SQL"],
        "changed": not same_sql,
        "same_words": all(plain(original[f]) == plain(corrected[f])
                          for f in ("question", "evidence")),
        "saved": bool(row["correct"]),
    }


def rescore(job: tuple[dict, str]) -> dict:
    """Score one answer with both gold queries."""
    item, db_dir = job
    db = Database(Path(db_dir) / item["db_id"] / f"{item['db_id']}.sqlite")
    old = execution_match(db, item["gold"], item["pred"], metric="bird")
    new, unusable = {"correct": item["saved"], "reason": ""}, False
    if item["changed"]:
        try:
            # a query that does not run is always wrong, so the key is tested with itself first
            execution_match(db, item["new_gold"], "SELECT 1", metric="bird")
            new = execution_match(db, item["new_gold"], item["pred"], metric="bird")
        except ValueError:
            unusable = True
    return {**item, "old": item["saved"], "again": old["correct"], "new": new["correct"],
            "unusable": unusable,
            "timeout": "timed out" in old["reason"] + new["reason"]}


def line(name: str, rows: list[dict]) -> str:
    """One table row: original score, corrected score and the paired difference."""
    old = np.array([r["old"] for r in rows], dtype=float)
    new = np.array([r["new"] for r in rows], dtype=float)
    (a, a_low, a_high), (b, b_low, b_high) = bootstrap_ci(old), bootstrap_ci(new)
    diff, low, high = paired_bootstrap_diff(old, new)
    return (f"| {name} | {len(rows)} | {pct(a)} ({int(old.sum())}) [{pct(a_low)}, {pct(a_high)}] | "
            f"{pct(b)} ({int(new.sum())}) [{pct(b_low)}, {pct(b_high)}] | "
            f"{100 * diff:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] |")


def between(runs: dict[str, list[dict]]) -> list[str]:
    """Paired differences between runs on the same questions, with both sets of keys."""
    out = ["", "## Between runs, all questions", "",
           "| Comparison | Original keys (points) | Corrected keys (points) |", "|---|---|---|"]
    for first, second in combinations(runs, 2):
        a, b = ({r["id"]: r for r in runs[name]} for name in (first, second))
        if set(a) != set(b):
            continue
        cells = []
        for key in ("old", "new"):
            diff, low, high = paired_bootstrap_diff(
                np.array([a[i][key] for i in sorted(a)]), np.array([b[i][key] for i in sorted(a)])
            )
            cells.append(f"{100 * diff:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]")
        out.append(f"| {second} minus {first} | {cells[0]} | {cells[1]} |")
    return out


def build_report(runs: dict[str, list[dict]]) -> str:
    """Markdown with totals only."""
    head = ["| Run | N | Original keys | Corrected keys | Difference (points) |",
            "|---|---|---|---|---|"]
    out = ["# BIRD runs scored with corrected gold queries", "",
           "Made by `eval/rescore_bird.py`. In brackets: 95% bootstrap intervals.", "",
           "## All questions", "", *head, *(line(n, r) for n, r in runs.items()), "",
           "## Only questions whose question and hint were not reworded", "", *head,
           *(line(n, [x for x in r if x["same_words"]]) for n, r in runs.items()), "",
           "## What changed", "",
           "| Run | Keys corrected | Wrong became right | Right became wrong | "
           "Corrected keys that do not run |", "|---|---|---|---|---|"]
    for name, rows in runs.items():
        out.append(f"| {name} | {sum(r['changed'] for r in rows)} | "
                   f"{sum(r['new'] and not r['old'] for r in rows)} | "
                   f"{sum(r['old'] and not r['new'] for r in rows)} | "
                   f"{sum(r['unusable'] for r in rows)} |")
    if len(runs) > 1:
        out += between(runs)
    return "\n".join(out) + "\n"


def by_id(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {f"bird_{r['question_id']}": r for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--db-dir", type=Path, required=True)
    parser.add_argument("--exclude", nargs="+", default=[], metavar="ID")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    original, corrected = by_id(args.original), by_id(args.corrected)
    runs = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for path in args.runs:
            rows, _, _ = prepare_run(load_run(path), set(args.exclude))
            jobs = [(plan(r, original[r["id"]], corrected[r["id"]]), str(args.db_dir))
                    for r in rows]
            done = list(pool.map(rescore, jobs))
            # a timeout can come from the other workers, so those are repeated alone
            done = [rescore((r, str(args.db_dir))) if r["timeout"] or r["unusable"] else r
                    for r in done]
            differ = sum(r["again"] != r["saved"] for r in done)
            print(f"{path.stem}: {len(done)} answers, {differ} differ from the saved score "
                  "with the original keys", flush=True)
            runs[path.stem] = done
    report = build_report(runs)
    args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
