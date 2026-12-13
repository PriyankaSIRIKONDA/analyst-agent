"""Build the worked-examples file for ``run_eval.py --examples`` from the BIRD train set.

Usage (use an absolute path for --train):
    python eval/make_examples.py --train F:\\Downloads\\bird_train\\train.json

The train set (train.json, with db_id, question, evidence and SQL per record) comes from the
BIRD site; its databases are not the ones in the dev and mini-dev sets, so showing its solved
questions to the writer teaches the style of answer without revealing any test answer. As a
second guard, every record whose database or question also appears in --gold is dropped.

The output (data/bird/train_examples.jsonl by default) is git-ignored like the rest of the
BIRD data (CC BY-SA 4.0): download it yourself, do not commit it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def read_json(path: Path):
    for encoding in ENCODINGS:
        try:
            return json.loads(path.read_text(encoding=encoding))
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Could not read {path} as text.")


def find_train_file(path: Path) -> Path:
    """The file itself, or train.json somewhere under a folder."""
    if path.is_file():
        return path
    found = sorted(path.rglob("train.json")) if path.is_dir() else []
    if not found:
        raise SystemExit(f"No train.json at or under {path}.")
    return found[0]


def load_gold(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def build_examples(records: list[dict], gold: list[dict]) -> tuple[list[dict], dict]:
    """Keep the train records that share neither a database nor a question with the gold
    file. Returns the examples and counts of what was dropped."""
    gold_dbs = {str(g.get("db_id")) for g in gold if g.get("db_id")}
    gold_questions = {str(g.get("question", "")).strip().lower() for g in gold}
    kept, seen = [], set()
    dropped = {"same_database": 0, "same_question": 0, "incomplete": 0, "duplicate": 0}
    for rec in records:
        question = str(rec.get("question") or "").strip()
        sql = str(rec.get("SQL") or rec.get("sql") or "").strip()
        db_id = str(rec.get("db_id") or "")
        if not question or not sql:
            dropped["incomplete"] += 1
            continue
        if db_id in gold_dbs:
            dropped["same_database"] += 1
            continue
        if question.lower() in gold_questions:
            dropped["same_question"] += 1
            continue
        key = (db_id, question.lower())
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        kept.append({
            "question": question,
            "evidence": str(rec.get("evidence") or "").strip(),
            "sql": " ".join(sql.split()),
            "db_id": db_id,
        })
    return kept, dropped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--train", type=Path, required=True,
                        help="BIRD train.json, or a folder that contains it")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "bird" / "bird150.jsonl",
                        help="The test questions to keep out (default: the 148-question file)")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "data" / "bird" / "train_examples.jsonl")
    args = parser.parse_args(argv)

    train = find_train_file(args.train)
    records = read_json(train)
    if not isinstance(records, list):
        raise SystemExit(f"{train} is not a list of records.")
    if not args.gold.is_file():
        raise SystemExit(f"--gold {args.gold}: no such file (eval/load_bird.py makes it).")
    kept, dropped = build_examples(records, load_gold(args.gold))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for row in kept:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Read {len(records)} records from {train}")
    print(f"Dropped: {dropped}")
    print(f"Wrote {len(kept)} examples to {args.out}")


if __name__ == "__main__":
    main()
