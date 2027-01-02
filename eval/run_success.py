"""Do the success labels say what a person would say? Scripted conversations, real query results.

conversations.jsonl holds pairs of questions written by the author of this project, each with the
label a person would give to the first answer. The queries run on the demo shop, then the same code
as in production decides. No model and no API key.

This checks the rules against the cases they were made for. It is NOT the validation with real
users that docs/success-metric.md asks for.

    python eval/run_success.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from analyst_agent.db import Database
from analyst_agent.success import Turn, add_turn, label

ROOT = Path(__file__).resolve().parents[1]
START = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)


def judge(case: dict, db: Database) -> dict:
    """What the rules make of one pair of questions."""
    turns = []
    for number, asked in enumerate((case["first"], case["next"])):
        result = db.run_sql(asked["sql"])
        if not result["ok"]:
            raise SystemExit(f"{case['id']}: {result['error']}")
        turn = Turn(str(number), START + timedelta(seconds=asked.get("after_s", 0)), "u",
                    asked["question"], sql=asked["sql"], result=result)
        turns.append(add_turn(turn, turns[:number]))
    first, second = turns
    return {"kind": second.kind, "comparison": second.comparison,
            "label": label(first, [second], second.at)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conversations", type=Path, default=ROOT / "eval/conversations.jsonl")
    parser.add_argument("--min-right", type=float, default=0.0, help="fail below this share")
    args = parser.parse_args(argv)
    db = Database(ROOT / "data" / "demo.db")
    cases = [json.loads(x) for x in args.conversations.read_text("utf-8").splitlines() if x]
    right = 0
    for case in cases:
        found = judge(case, db)
        right += found["label"] == case["label"]
        for what, value in found.items():
            if value != case[what]:
                print(f"{case['id']}: {what} is {value}, a person says {case[what]}")
    print(f"{right} of {len(cases)} scripted conversations get the label a person would give")
    return int(right / len(cases) < args.min_right)


if __name__ == "__main__":
    sys.exit(main())
