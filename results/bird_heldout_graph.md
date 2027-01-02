# Results

## Run configuration

- `bird_heldout_graph`: engine=graph, model=gemini/gemini-3.5-flash-lite, use_docs=True, use_repair=True, use_evidence=True, metric=bird, max_steps=8, last_step_finish=True, answer_rules=True, sql_timeout=30.0, gold=bird_heldout.jsonl, database=sqlite, docs_store=bm25, knowledge=None, candidates=1, value_search=False, result_check=False, examples=None, model_api_base=None, git_commit=e80ef2c

## Execution accuracy (95% bootstrap CI, 1000 resamples)

| Run | Model | Docs | Repair | N | Accuracy | 95% CI |
|---|---|---|---|---|---|---|
| bird_heldout_graph | gemini/gemini-3.5-flash-lite | True | True | 349 | 59.0% | [53.9%, 63.9%] |

## Latency, tokens and cost per question

| Run | Median latency (ms) | p95 latency (ms) | Prompt tokens | Completion tokens | Cost (USD) | Tool calls | Repairs |
|---|---|---|---|---|---|---|---|
| bird_heldout_graph | 11961 | 18858 | 4584 | 182 | 0.00182 | 11.0 | 0.15 |

## Status of each run

| Run | ok | max_steps | sql_error | llm_error | no_answer |
|---|---|---|---|---|---|
| bird_heldout_graph | 340 | 0 | 3 | 0 | 0 |

## Failure reasons (wrong answers only)

| Run | no_sql | pred_sql_error | result_mismatch |
|---|---|---|---|
| bird_heldout_graph | 9 | 0 | 134 |

## Accuracy by difficulty

| Run | Difficulty | N | Accuracy |
|---|---|---|---|
| bird_heldout_graph | challenging | 65 | 49.2% |
| bird_heldout_graph | moderate | 176 | 56.2% |
| bird_heldout_graph | simple | 108 | 69.4% |
