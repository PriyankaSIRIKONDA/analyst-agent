# Results

## Run configuration

- `bird_graph`: engine=graph, model=gemini/gemini-3.5-flash-lite, use_docs=True, use_repair=True, use_evidence=True, metric=bird, max_steps=8, last_step_finish=True, answer_rules=True, sql_timeout=30.0, gold=bird150.jsonl, database=sqlite, docs_store=bm25, knowledge=None, candidates=1, value_search=False, result_check=False, examples=None, git_commit=3a03f8e
- `bird_accuracy`: engine=graph, model=gemini/gemini-3.5-flash-lite, use_docs=True, use_repair=True, use_evidence=True, metric=bird, max_steps=8, last_step_finish=True, answer_rules=True, sql_timeout=30.0, gold=bird150.jsonl, database=sqlite, docs_store=bm25, knowledge=None, candidates=5, value_search=True, result_check=True, examples=None, git_commit=3a03f8e

## Questions left out

- `bird_graph`: duplicate question counted once: bird_138
- `bird_accuracy`: duplicate question counted once: bird_138

## Execution accuracy (95% bootstrap CI, 1000 resamples)

| Run | Model | Docs | Repair | N | Accuracy | 95% CI |
|---|---|---|---|---|---|---|
| bird_graph | gemini/gemini-3.5-flash-lite | True | True | 148 | 66.9% | [58.8%, 75.0%] |
| bird_accuracy | gemini/gemini-3.5-flash-lite | True | True | 148 | 63.5% | [56.1%, 71.6%] |

## Latency, tokens and cost per question

| Run | Median latency (ms) | p95 latency (ms) | Prompt tokens | Completion tokens | Cost (USD) | Tool calls | Repairs |
|---|---|---|---|---|---|---|---|
| bird_graph | 15586 | 33656 | 5062 | 187 | 0.00197 | 11.5 | 0.21 |
| bird_accuracy | 30998 | 59622 | 16705 | 538 | 0.00644 | 14.7 | 0.02 |

## Status of each run

| Run | ok | max_steps | sql_error | llm_error | no_answer |
|---|---|---|---|---|---|
| bird_graph | 144 | 0 | 2 | 0 | 0 |
| bird_accuracy | 146 | 0 | 0 | 0 | 0 |

## Failure reasons (wrong answers only)

| Run | no_sql | pred_sql_error | result_mismatch |
|---|---|---|---|
| bird_graph | 4 | 0 | 45 |
| bird_accuracy | 3 | 0 | 51 |

## Accuracy by difficulty

| Run | Difficulty | N | Accuracy |
|---|---|---|---|
| bird_graph | challenging | 36 | 61.1% |
| bird_graph | moderate | 72 | 56.9% |
| bird_graph | simple | 40 | 90.0% |
| bird_accuracy | challenging | 36 | 55.6% |
| bird_accuracy | moderate | 72 | 58.3% |
| bird_accuracy | simple | 40 | 80.0% |

## Paired comparison

`bird_accuracy` minus `bird_graph` on 148 shared questions (the same resampled questions are used for both runs):

- Accuracy difference: -3.4 points, 95% CI [-8.8, +2.0] (CI includes 0, no clear difference).
