# Results

## Run configuration

- `bird_rules`: model=gemini/gemini-3.5-flash-lite, use_docs=True, use_repair=True, use_evidence=True, metric=bird, max_steps=8, last_step_finish=False, answer_rules=True, sql_timeout=30.0, gold=bird150.jsonl, git_commit=196137f
- `bird_graph`: engine=graph, model=gemini/gemini-3.5-flash-lite, use_docs=True, use_repair=True, use_evidence=True, metric=bird, max_steps=8, last_step_finish=True, answer_rules=True, sql_timeout=30.0, gold=bird150.jsonl, database=sqlite, docs_store=bm25, knowledge=None, candidates=1, value_search=False, result_check=False, examples=None, git_commit=3a03f8e

## Questions left out

- `bird_rules`: duplicate question counted once: bird_138
- `bird_graph`: duplicate question counted once: bird_138

## Execution accuracy (95% bootstrap CI, 1000 resamples)

| Run | Model | Docs | Repair | N | Accuracy | 95% CI |
|---|---|---|---|---|---|---|
| bird_rules | gemini/gemini-3.5-flash-lite | True | True | 148 | 58.8% | [51.4%, 66.2%] |
| bird_graph | gemini/gemini-3.5-flash-lite | True | True | 148 | 66.9% | [58.8%, 75.0%] |

## Latency, tokens and cost per question

| Run | Median latency (ms) | p95 latency (ms) | Prompt tokens | Completion tokens | Cost (USD) | Tool calls | Repairs |
|---|---|---|---|---|---|---|---|
| bird_rules | 27642 | 32805 | 14087 | 329 | 0.00437 | 7.1 | 0.03 |
| bird_graph | 15586 | 33656 | 5062 | 187 | 0.00197 | 11.5 | 0.21 |

## Status of each run

| Run | ok | max_steps | sql_error | llm_error | no_answer |
|---|---|---|---|---|---|
| bird_rules | 113 | 35 | 0 | 0 | 0 |
| bird_graph | 144 | 0 | 2 | 0 | 0 |

## Failure reasons (wrong answers only)

| Run | no_sql | pred_sql_error | result_mismatch |
|---|---|---|---|
| bird_rules | 35 | 0 | 26 |
| bird_graph | 4 | 0 | 45 |

## Accuracy by difficulty

| Run | Difficulty | N | Accuracy |
|---|---|---|---|
| bird_rules | challenging | 36 | 44.4% |
| bird_rules | moderate | 72 | 50.0% |
| bird_rules | simple | 40 | 87.5% |
| bird_graph | challenging | 36 | 61.1% |
| bird_graph | moderate | 72 | 56.9% |
| bird_graph | simple | 40 | 90.0% |

## Paired comparison

`bird_graph` minus `bird_rules` on 148 shared questions (the same resampled questions are used for both runs):

- Accuracy difference: +8.1 points, 95% CI [+2.0, +14.9] (CI excludes 0).
