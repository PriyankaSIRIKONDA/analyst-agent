# Results

## Run configuration

- `bird_full`: model=gemini/gemini-3.5-flash-lite, use_docs=True, use_repair=True, use_evidence=True, metric=bird, max_steps=8, sql_timeout=30.0, gold=bird150.jsonl, git_commit=f59ef08 (96 rows) + e72132e (52 rows)
- `bird_graph`: engine=graph, model=gemini/gemini-3.5-flash-lite, use_docs=True, use_repair=True, use_evidence=True, metric=bird, max_steps=8, last_step_finish=True, answer_rules=True, sql_timeout=30.0, gold=bird150.jsonl, database=sqlite, docs_store=bm25, knowledge=None, candidates=1, value_search=False, result_check=False, examples=None, git_commit=3a03f8e

## Questions left out

- `bird_full`: left out with --exclude: bird_701
- `bird_full`: duplicate question counted once: bird_138
- `bird_graph`: duplicate question counted once: bird_138

## Execution accuracy (95% bootstrap CI, 1000 resamples)

| Run | Model | Docs | Repair | N | Accuracy | 95% CI |
|---|---|---|---|---|---|---|
| bird_full | gemini/gemini-3.5-flash-lite | True | True | 148 | 54.1% | [45.9%, 62.2%] |
| bird_graph | gemini/gemini-3.5-flash-lite | True | True | 148 | 66.9% | [58.8%, 75.0%] |

## Latency, tokens and cost per question

| Run | Median latency (ms) | p95 latency (ms) | Prompt tokens | Completion tokens | Cost (USD) | Tool calls | Repairs |
|---|---|---|---|---|---|---|---|
| bird_full | 27226 | 51284 | 12707 | 332 | 0.00415 | 7.0 | 0.04 |
| bird_graph | 15586 | 33656 | 5062 | 187 | 0.00197 | 11.5 | 0.21 |

## Status of each run

| Run | ok | max_steps | sql_error | llm_error | no_answer |
|---|---|---|---|---|---|
| bird_full | 119 | 29 | 0 | 0 | 0 |
| bird_graph | 144 | 0 | 2 | 0 | 0 |

## Failure reasons (wrong answers only)

| Run | no_sql | pred_sql_error | result_mismatch |
|---|---|---|---|
| bird_full | 29 | 0 | 39 |
| bird_graph | 4 | 0 | 45 |

## Accuracy by difficulty

| Run | Difficulty | N | Accuracy |
|---|---|---|---|
| bird_full | challenging | 36 | 47.2% |
| bird_full | moderate | 72 | 44.4% |
| bird_full | simple | 40 | 77.5% |
| bird_graph | challenging | 36 | 61.1% |
| bird_graph | moderate | 72 | 56.9% |
| bird_graph | simple | 40 | 90.0% |

## Paired comparison

`bird_graph` minus `bird_full` on 148 shared questions (the same resampled questions are used for both runs):

- Accuracy difference: +12.8 points, 95% CI [+5.4, +20.9] (CI excludes 0).
