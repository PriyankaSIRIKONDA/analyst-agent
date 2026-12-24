"""Run the graph on the same questions with several models and write one comparison table.

    python eval/compare_models.py --min-interval 4
    python eval/compare_models.py --models gemini/gemini-3.5-flash-lite,mistral/mistral-small-latest
    python eval/compare_models.py --pg --docs-store pgvector --out results/models.md

Every model gets the same questions, limits, documents and scorer. The run files are written to
results/compare/ and are continued, not restarted, when the command is run again (free tiers have
a daily quota). The first model is the reference of the paired differences. A model whose API key
is missing is listed as not run: no number is ever filled in for it.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_eval  # noqa: E402
from analyze import load_run, pair_runs, paired_bootstrap_diff, pct, summarise  # noqa: E402
from check_gates import measure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = "gemini/gemini-3.5-flash-lite,mistral/mistral-small-latest"
KEYS = {"gemini": "GEMINI_API_KEY", "mistral": "MISTRAL_API_KEY", "groq": "GROQ_API_KEY",
        "openai": "OPENAI_API_KEY"}


def missing_key(model: str) -> str | None:
    """The environment variable this model needs and does not have, or None."""
    name = KEYS.get(model.split("/", 1)[0])
    if name == "OPENAI_API_KEY" and os.getenv("MODEL_API_BASE"):  # a self-hosted server
        return None
    return name if name and not os.getenv(name) else None


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def run_model(model: str, args: argparse.Namespace) -> list[dict]:
    out = args.runs_dir / f"{slug(model)}.jsonl"
    argv = ["--engine", "graph", "--model", model, "--gold", str(args.gold), "--out", str(out),
            "--resume", "--min-interval", str(args.min_interval), "--docs-store", args.docs_store]
    argv += ["--pg"] if args.pg else []
    argv += ["--limit", str(args.limit)] if args.limit else []
    run_eval.run_all(run_eval.parse_args(argv))
    return load_run(out)


def cell(value: float | None, fmt=pct) -> str:
    return "n/a" if value is None else fmt(value)


def table(runs: dict[str, list[dict]], not_run: dict[str, str]) -> str:
    lines = [
        "| Model | N | Accuracy | 95% CI | French | Cites the document | Invented numbers | "
        "p50 | p95 | Cost / question |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, rows in runs.items():
        s, m = summarise(rows), measure(rows)
        french = m["accuracy_by_lang"].get("fr")
        lines.append(
            f"| `{model}` | {s['n']} | {pct(s['accuracy'])} | "
            f"[{pct(s['ci_low'])}, {pct(s['ci_high'])}] | {cell(french)} | "
            f"{cell(m['doc_citation_rate'])} | {cell(m['hallucination_rate'])} | "
            f"{s['latency_median_ms'] / 1000:.1f} s | {s['latency_p95_ms'] / 1000:.1f} s | "
            f"{cell(s['cost_usd'], lambda c: f'${c:.5f}')} |"
        )
    lines += [f"| `{model}` | not run: {why} |||||||||" for model, why in not_run.items()]
    names = list(runs)
    for other in names[1:]:
        shared, a, b = pair_runs(runs[names[0]], runs[other])
        diff, low, high = paired_bootstrap_diff(a, b)
        lines += ["", f"`{other}` minus `{names[0]}` on {len(shared)} shared questions: "
                  f"{100 * diff:+.1f} points, 95% CI [{100 * low:+.1f}, {100 * high:+.1f}]."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=DEFAULT_MODELS, help="comma-separated LiteLLM names")
    parser.add_argument("--gold", type=Path, default=ROOT / "eval" / "demo_gold.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-interval", type=float, default=0.0)
    parser.add_argument("--pg", action="store_true")
    parser.add_argument("--docs-store", choices=["bm25", "pgvector"], default="bm25")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results" / "compare")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "models.md")
    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env")
    # one model for every node: a per-node override would mix models inside a row of the table
    for name in ("MODEL_ROUTER", "MODEL_SQL_WRITER", "MODEL_EXPLAINER", "MODEL_FALLBACK"):
        os.environ[name] = ""

    runs, not_run = {}, {}
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        needed = missing_key(model)
        if needed:
            not_run[model] = f"{needed} is not set"
            continue
        try:
            runs[model] = run_model(model, args)
        except run_eval.StoppedEarly:
            not_run[model] = "stopped after repeated model errors; run again to continue"
    if not runs:
        print("No model could run:\n" + "\n".join(f"- {m}: {w}" for m, w in not_run.items()))
        return 2
    text = "# Model comparison\n\nGraph engine, same questions and limits for every model.\n\n"
    text += table(runs, not_run)
    n = max(len(rows) for rows in runs.values())
    text += f"\n{n} questions from `{args.gold.name}`, one run per model.\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 1 if not_run else 0


if __name__ == "__main__":
    sys.exit(main())
