"""Retrieval eval: does search_docs find the section that answers the question?

No LLM is involved, so this runs in CI on every push. For each question of rag_gold.jsonl it
records the rank of the first relevant section and reports:

* hit@1      the best hit is relevant
* recall@k   a relevant section is in the top k (k = what the agent sees, 4 by default)
* MRR        mean reciprocal rank of the first relevant hit

Examples:
    python eval/run_rag_eval.py                       # BM25 over data/docs (offline)
    python eval/run_rag_eval.py --store pgvector      # RAG_DATABASE_URL + EMBED_MODEL
    python eval/run_rag_eval.py --store pgvector --min-recall 0.8 --out results/rag.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def load_gold(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def first_relevant_rank(hits: list[dict], relevant: list[str]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if hit["id"] in relevant:
            return rank
    return None


def evaluate(store, gold: list[dict], k: int) -> dict:
    rows = []
    for item in gold:
        hits = store.search(item["question"], top_k=k)
        rank = first_relevant_rank(hits, item["relevant"])
        rows.append({
            "id": item["id"],
            "rank": rank,
            "top": [h["id"] for h in hits],
            "best_similarity": hits[0].get("similarity") if hits else None,
        })
    n = len(rows)
    found = [r["rank"] for r in rows if r["rank"] is not None]
    return {
        "n": n,
        "k": k,
        "hit_at_1": round(sum(1 for r in found if r == 1) / n, 4),
        "recall_at_k": round(len(found) / n, 4),
        "mrr": round(sum(1 / r for r in found) / n, 4),
        "misses": [r for r in rows if r["rank"] is None],
        "rows": rows,
    }


def open_store(name: str, docs: Path):
    if name == "bm25":
        from analyst_agent.tools import DocsIndex

        return DocsIndex.from_file(docs), "bm25"
    from analyst_agent.rag import PgVectorStore, embedder_from_env

    url = os.getenv("RAG_DATABASE_URL")
    if not url:
        raise SystemExit("--store pgvector needs RAG_DATABASE_URL")
    store = PgVectorStore(url, embedder_from_env())
    return store, f"pgvector/{store.embedder.model}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, default=ROOT / "eval" / "rag_gold.jsonl")
    parser.add_argument("--docs", type=Path, default=ROOT / "data" / "docs")
    parser.add_argument("--store", choices=["bm25", "pgvector"], default="bm25")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--min-recall", type=float, default=None,
                        help="exit 1 if recall@k is below this (a CI gate)")
    parser.add_argument("--out", type=Path, default=None, help="write the full report as JSON")
    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env")

    store, label = open_store(args.store, args.docs)
    report = {"store": label, **evaluate(store, load_gold(args.gold), args.k)}
    print(f"{label}: hit@1 {report['hit_at_1']:.2f}  recall@{args.k} {report['recall_at_k']:.2f}"
          f"  MRR {report['mrr']:.2f}  (n={report['n']})")
    for miss in report["misses"]:
        print(f"  miss {miss['id']}: top {miss['top']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.min_recall is not None and report["recall_at_k"] < args.min_recall:
        print(f"recall@{args.k} {report['recall_at_k']:.2f} is below {args.min_recall:.2f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
