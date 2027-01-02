# Reproduce the BIRD results

Everything needed to get the two BIRD numbers again, or to check them without calling a model. The main
one is 59.0% on 349 held-out questions. The other is 66.9% on the 148 questions used during development.

## The held-out result: 59.0%

| | |
|---|---|
| Result | 59.0% (206 of 349), 95% interval 53.9% to 63.9% |
| Questions | the 349 of BIRD mini-dev that are not in the first set: [`eval/bird_heldout_ids.txt`](../eval/bird_heldout_ids.txt) |
| Code | commit `e80ef2c` |
| Model, settings, metric | the same as in the table below |
| Answers | [`results/bird_heldout_graph.jsonl`](../results/bird_heldout_graph.jsonl) |

```bash
python eval/analyze.py results/bird_heldout_graph.jsonl --out check.md
```

To run it again, follow the steps below on commit `e80ef2c` with the question file from
[heldout-plan.md](heldout-plan.md). Please do not read its wrong answers to improve the agent: the set
would stop being held out.

## With corrected answers: 60.2%

Download `data/arcwise_plat_sql_only_with_diff.json` from
[uiuc-kang-lab/text_to_sql_benchmarks](https://github.com/uiuc-kang-lab/text_to_sql_benchmarks) (used here:
commit `fe76604`) and BIRD mini-dev, then (no key needed):

```bash
python eval/rescore_bird.py results/bird_heldout_graph.jsonl --corrected <that file> \
    --original <folder>/mini_dev_sqlite.json --db-dir <folder>/dev_databases --out check.md
```

## The development result: 66.9%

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

66.9% is not: three prompt rules were written after reading errors on these same questions. 59.0% is the
fairer one, with unused questions and rules fixed in advance. Two limits remain: the 11 databases are the
same in both sets, and BIRD is public, so the model may have seen it in training.

## The checks that need no model

```bash
pytest -q
python eval/run_attacks.py
python eval/run_rag_eval.py
python eval/run_success.py
python eval/run_row_access.py --admin-url postgresql://...    # a throwaway Postgres with pgvector
```
