"""Release gates: exit 1 when a run breaks any limit in gates.json.

check_regression.py compares one number (accuracy) with a stored baseline. This checks
everything a release depends on, and names each question that used to be right:

    python eval/check_gates.py results/run_X.jsonl
    python eval/check_gates.py results/run_X.jsonl --baseline results/run_old.jsonl
    python eval/check_gates.py results/run_X.jsonl --summary "$GITHUB_STEP_SUMMARY"

Measures
* accuracy, overall and per language
* hallucination rate: answers with a number that is not in the data (grounding.py), over all
  answered questions
* document citation rate, on the questions that need a document
* failed rate: questions that ended with a model, tool or timeout error
* p95 latency and mean cost per question
* newly wrong: right in --baseline, wrong now (same question ids)

The limits in gates.json are targets chosen before any real run of the graph on this question
set. Tighten them from the first accepted run; do not loosen them to make a run pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import load_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAILED = ("llm_error", "tool_error", "timeout")


def share(flags: list[bool]) -> float | None:
    """Mean of a list of booleans, None when it is empty (nothing to measure)."""
    return sum(flags) / len(flags) if flags else None


def measure(rows: list[dict]) -> dict:
    """The gated numbers of one run. None means the run holds no data for that measure."""
    answered = [r for r in rows if r.get("answer") and "unsupported_numbers" in r]
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    langs = sorted({r.get("lang", "en") for r in rows})
    return {
        "n": len(rows),
        "accuracy": share([bool(r["correct"]) for r in rows]),
        "accuracy_by_lang": {
            lang: share([bool(r["correct"]) for r in rows if r.get("lang", "en") == lang])
            for lang in langs
        },
        "hallucination_rate": share([bool(r["unsupported_numbers"]) for r in answered]),
        "doc_citation_rate": share([r["doc_cited"] for r in rows if "doc_cited" in r]),
        "failed_rate": share([r.get("status") in FAILED for r in rows]),
        "p95_latency_ms": float(np.percentile([r["latency_ms"] for r in rows], 95)),
        "cost_per_question_usd": float(np.mean(costs)) if costs else None,
    }


def newly_wrong(rows: list[dict], baseline: list[dict]) -> list[str]:
    """Ids right in the baseline and wrong now. Questions missing from either run are skipped."""
    was_right = {r["id"] for r in baseline if r["correct"]}
    return sorted(r["id"] for r in rows if not r["correct"] and r["id"] in was_right)


@dataclass(frozen=True)
class Check:
    name: str
    value: float | None
    limit: float
    at_least: bool  # True: value must be >= limit, False: <= limit

    @property
    def ok(self) -> bool:
        if self.value is None:  # nothing measured: a gate that cannot run must not pass
            return False
        return self.value >= self.limit if self.at_least else self.value <= self.limit


def run_checks(rows: list[dict], gates: dict, baseline: list[dict] | None = None) -> list[Check]:
    """One Check per limit in `gates`. Leave a limit out of the file to switch it off."""
    m = measure(rows)
    checks = []

    def add(key: str, name: str, value, at_least: bool) -> None:
        if key in gates:
            checks.append(Check(name, value, gates[key], at_least))

    add("min_accuracy", "accuracy", m["accuracy"], True)
    for lang, limit in gates.get("min_accuracy_by_lang", {}).items():
        checks.append(Check(f"accuracy ({lang})", m["accuracy_by_lang"].get(lang), limit, True))
    add("max_hallucination_rate", "hallucination rate", m["hallucination_rate"], False)
    add("min_doc_citation_rate", "document citation rate", m["doc_citation_rate"], True)
    add("max_failed_rate", "failed rate", m["failed_rate"], False)
    add("max_p95_latency_ms", "p95 latency (ms)", m["p95_latency_ms"], False)
    if m["cost_per_question_usd"] is not None:  # a local model has no price
        add("max_cost_per_question_usd", "cost per question (USD)",
            m["cost_per_question_usd"], False)
    if baseline is not None:
        add("max_newly_wrong", "newly wrong questions",
            float(len(newly_wrong(rows, baseline))), False)
    return checks


def report(checks: list[Check], regressed: list[str]) -> str:
    lines = ["| Gate | Value | Limit | Result |", "|---|---|---|---|"]
    for c in checks:
        value = "not measured" if c.value is None else f"{c.value:.4g}"
        lines.append(f"| {c.name} | {value} | {'≥' if c.at_least else '≤'} {c.limit:g} | "
                     f"{'pass' if c.ok else '**FAIL**'} |")
    if regressed:
        lines += ["", f"Right in the baseline, wrong now: {', '.join(regressed)}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gates", type=Path, default=ROOT / "eval" / "gates.json")
    parser.add_argument("--baseline", type=Path, default=None, help="an earlier accepted run")
    parser.add_argument("--summary", type=Path, default=None, help="append the table to this file")
    args = parser.parse_args(argv)

    rows = load_run(args.run)
    if not rows:
        print(f"{args.run} is empty: nothing to gate.")
        return 1
    baseline = load_run(args.baseline) if args.baseline else None
    checks = run_checks(rows, json.loads(args.gates.read_text("utf-8")), baseline)
    text = report(checks, newly_wrong(rows, baseline) if baseline else [])
    print(text)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as out:
            out.write(f"### Gates: {args.run.stem}\n\n{text}\n")
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
