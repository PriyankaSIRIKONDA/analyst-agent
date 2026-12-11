"""Build a correction memory from a baseline run, to measure what corrections are worth.

The question it answers: if an expert fixes the questions the agent got wrong, how much better
does the agent get on *other* questions it has never seen corrected?

1. The gold questions are split at random (fixed seed) into a fix set and a held-out set.
2. For each fix-set question the baseline run got wrong, the gold SQL becomes an approved
   query correction, as if an analyst had written down the right answer. Questions the
   baseline got right are not added: in real use nobody corrects a right answer.
3. Rerun the agent with these corrections and compare the two runs on the held-out
   questions only (the fix-set ids are written to a file for ``analyze.py --exclude``).

    python eval/run_eval.py --engine graph --gold G --out results/run_base.jsonl
    python eval/make_corrections.py --gold G --baseline results/run_base.jsonl
    python eval/run_eval.py --engine graph --gold G --knowledge results/knowledge \\
        --out results/run_corrected.jsonl
    python eval/analyze.py results/run_base.jsonl results/run_corrected.jsonl \\
        --exclude $(cat results/knowledge/fix_ids.txt)

Corrections are kept per database (``<db_id>.db``), so a fix for one database never reaches a
question about another. Only the gold SQL goes in: the evidence hint stays with the question.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyst_agent.knowledge import KnowledgeStore  # noqa: E402
from run_eval import knowledge_file_name, load_gold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def split_ids(items: list[dict], fix_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Random split, stratified by difficulty so both halves are alike. Returns (fix, held_out)."""
    if not 0 < fix_fraction < 1:
        raise ValueError("--fix-fraction must be between 0 and 1.")
    rng = random.Random(seed)
    groups: dict[str, list[str]] = defaultdict(list)
    for item in items:
        groups[str(item.get("difficulty") or "")].append(item["id"])
    fix: list[str] = []
    for ids in groups.values():
        ids = sorted(ids)
        rng.shuffle(ids)
        fix.extend(ids[: round(len(ids) * fix_fraction)])
    fix_set = set(fix)
    order = [item["id"] for item in items]
    return [i for i in order if i in fix_set], [i for i in order if i not in fix_set]


def load_run(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {row["id"]: row for row in rows}


def make_corrections(
    gold: list[dict], baseline: dict[str, dict], out_dir: Path, fix_fraction: float, seed: int
) -> dict:
    """Write the stores and split files; return a summary."""
    fix, held_out = split_ids(gold, fix_fraction, seed)
    missing = [i for i in fix if i not in baseline]
    if missing:
        raise SystemExit(f"The baseline run has no row for {len(missing)} fix-set questions "
                         f"(first: {missing[0]}). Run it on the whole gold file first.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.db"):  # a fresh memory each time, never a mix of two runs
        old.unlink()
    by_id = {item["id"]: item for item in gold}
    stores: dict[str, KnowledgeStore] = {}
    added = []
    for item_id in fix:
        if baseline[item_id].get("correct"):
            continue
        item = by_id[item_id]
        name = knowledge_file_name(item)
        store = stores.setdefault(name, KnowledgeStore(out_dir / name))
        correction = store.propose("query", author="eval", question=item["question"],
                                   sql=item["gold_sql"])
        store.approve(correction.id, reviewer="eval")
        added.append(item_id)
    for store in stores.values():
        store.close()
    (out_dir / "fix_ids.txt").write_text("\n".join(fix) + "\n", encoding="utf-8")
    summary = {
        "seed": seed,
        "fix_fraction": fix_fraction,
        "fix_ids": fix,
        "held_out_ids": held_out,
        "corrected_ids": added,
        "stores": sorted(stores),
    }
    (out_dir / "split.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gold", type=Path, default=ROOT / "eval" / "demo_gold.jsonl")
    parser.add_argument("--baseline", type=Path, required=True, help="run_eval output, no memory")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "knowledge")
    parser.add_argument("--fix-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    summary = make_corrections(load_gold(args.gold), load_run(args.baseline), args.out_dir,
                               args.fix_fraction, args.seed)
    print(f"Fix set: {len(summary['fix_ids'])} questions, "
          f"{len(summary['corrected_ids'])} wrong in the baseline became corrections.")
    print(f"Held out: {len(summary['held_out_ids'])} questions (compare the runs on these).")
    print(f"Wrote {args.out_dir}/ ({', '.join(summary['stores']) or 'no stores'}), split.json "
          "and fix_ids.txt")


if __name__ == "__main__":
    main()
