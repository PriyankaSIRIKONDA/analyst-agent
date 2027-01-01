# Reproduce the main result

Everything needed to get the 66.9% again, or to check it without calling a model.

| | |
|---|---|
| Result | 66.9% (99 of 148), 95% interval 58.8% to 75.0% |
| Questions | 150 drawn from the 500 of BIRD mini-dev with seed 42. `bird_701` is left out and `bird_138` counts once |
| Code | commit `3a03f8e` |
| Model | `gemini/gemini-3.5-flash-lite` for every step |
| Settings | graph engine, at most 8 steps, answer rules on, evidence hints on, schema documents on (BM25), 30 s per query |
| Metric | BIRD execution accuracy: both result sets are equal as sets of rows |
| Interval | 1,000 bootstrap resamples of the questions, fixed seed |
| Answers | [`results/bird_graph.jsonl`](../results/bird_graph.jsonl): each question, its SQL, status, cost and time |

## Check the number (under a minute, no key)

```bash
pip install -r requirements.txt && pip install -e .
python eval/analyze.py results/bird_graph.jsonl --exclude bird_701 --out check.md
```

## Run it again (needs a Gemini key)

1. Download BIRD mini-dev from https://bird-bench.github.io/ and extract it.
2. Build the question file, then run:

```bash
git checkout 3a03f8e
python eval/load_bird.py --bird-dir <folder>
python eval/run_eval.py --engine graph --gold data/bird/bird150.jsonl --metric bird \
    --sql-timeout 30 --min-interval 4 --out results/again.jsonl
python eval/analyze.py results/bird_graph.jsonl results/again.jsonl --exclude bird_701
```

It makes about 3 model calls per question, so the free plan needs more than a day. A stopped run
continues with the same command plus `--resume`.

**Expect another number.** The model is not deterministic and the provider can change it. The last
command shows the difference with its interval: as long as that includes zero, the two runs agree.

**One gold query was rewritten for speed** (`bird_518`, same rows). Without that change it can pass the
30-second limit on recent SQLite versions. Details are in [evaluation.md](evaluation.md).

## Is it a fair number?

Not fully. Three prompt rules were written after reading errors on these same questions. A run on 349
unused questions is under way, with rules fixed in advance: [heldout-plan.md](heldout-plan.md).

## The checks that need no model

```bash
pytest -q
python eval/run_attacks.py
python eval/run_rag_eval.py
python eval/run_success.py
python eval/run_row_access.py --admin-url postgresql://...    # a throwaway Postgres with pgvector
```
