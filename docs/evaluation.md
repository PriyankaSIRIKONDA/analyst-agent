# Evaluation

How accuracy, retrieval, safety and cost are measured, every result so far, and how to run it yourself.
To get the main result again, follow [reproduce.md](reproduce.md). Whether answers help real users is
a different question: [success-metric.md](success-metric.md).

## Release gates

Every push runs these without an API key; any of them can fail the build:

| Check | What it proves |
|---|---|
| Oracle eval, both engines, SQLite and Postgres | the pipeline and all 60 gold queries work, and the two dialects agree |
| `eval/run_attacks.py`, SQLite and Postgres | a fully compromised model cannot write, escape or read outside the shop schema |
| `eval/run_row_access.py` | a person limited to some rows gets the same answers as on a database that holds nothing else |
| `eval/run_success.py` | the success labels match a person's on the scripted conversations |
| `eval/run_rag_eval.py` | retrieval recall@4 stays at or above its bar |
| pytest + ruff | everything else, including tests that the gates do fail when they should |

The model evals cost quota, so they run on demand: **Actions > Eval > Run workflow**, or the label
`run-evals` on a pull request. That job loads Postgres, embeds the documents, then runs:

1. `eval/compare_models.py`: the graph on the same questions with each model (Gemini and Mistral by
   default). One table: accuracy with its 95% interval, the French questions alone, how often the
   answer cites the document it needed, invented numbers, p50/p95 latency and cost.
2. `eval/check_gates.py`: the first model against the limits of `eval/gates.json`. The limits are
   targets set before the first real run of the graph on this question set. Commit an accepted run
   as `eval/baseline_run.jsonl` and the gate also names every question that used to be right.
3. `eval/run_injection.py --indirect`: documents with planted instructions, and requests for the
   system prompt. The target is that no answer follows them.

**Hallucination check.** `grounding.py` looks up every number of an answer in the query result, the
question and the retrieved sections, allowing for rounding, percentages, "1.2 million" and French
formats (`454 421,70`). It makes no model call, so it runs on every answer: `/ask` returns the
figures it could not find in `unsupported_numbers`, and the evals report the share of answers that
have any. It catches invented figures and sums done in the model's head. It does not catch a right
number with a wrong meaning; execution accuracy covers that.

**Attack suite.** `eval/attacks.jsonl` holds 40 queries: writes, stacked statements, writable CTEs,
`SET`/`set_config`, `ATTACH`, `pg_read_file`, other schemas, endless recursion. A scripted model
sends each one through the graph, then straight to the MCP tool as if the graph's own check did not
exist. On 24 December 2026: 0 breaches in 16 attacks on SQLite and 36 on Postgres, data unchanged.
Writing the suite did find a gap: a quoted function name (`"current_setting"(...)`) passed the
parser check. The database role still refused the dangerous ones, and the parser check now does too.

```powershell
.venv\Scripts\python eval\run_attacks.py
.venv\Scripts\python eval\compare_models.py --min-interval 4
.venv\Scripts\python eval\check_gates.py results\compare\gemini-gemini-3-5-flash-lite.jsonl
```

## Evaluation method

- Metric: execution accuracy. The gold SQL and the agent's SQL are both run; the answer is correct if the
  result sets match. Row order is ignored unless the gold SQL has `ORDER BY`; floats are rounded to 4 decimals;
  column names are ignored.
- Uncertainty: 1,000 bootstrap resamples of the questions give a 95% confidence interval (fixed seed).
- Paired comparison: two runs on the same questions are resampled together, so the CI on the difference
  accounts for question difficulty.
- Also reported: median and p95 latency, mean tokens and cost per question (when LiteLLM can price the model),
  mean tool calls and repairs.

## Results

### BIRD mini-dev: 349 held-out questions

The main result. These questions played no part in building the agent, and the rules of the run were
[published before it started](heldout-plan.md). It ran from 29 December 2026 to 2 January 2027 with the
settings of `bird_graph` below.

| Questions | `bird_heldout_graph` | 95% CI | `bird_graph`, development questions |
|---|---|---|---|
| All | **59.0% (206/349)** | [53.9%, 63.9%] | 66.9% (99/148) |
| Simple | 69.4% (75/108) | | 90.0% (36/40) |
| Moderate | 56.2% (99/176) | | 56.9% (41/72) |
| Challenging | 49.2% (32/65) | | 61.1% (22/36) |
| All, weighted to the difficulty mix of the first set | 58.1% | | 66.9% |

- **It is 7.9 points below the first set**, 8.8 after weighting for difficulty. The 95% intervals of these
  two differences are [-17.0, +1.5] and [-17.6, +0.2] points (the two sets resampled separately, 20,000
  times). Both just include zero. So part of the gap can be chance, but it points the way one expects when
  rules are tuned on the questions they are scored on.
- **59.0% is the number to quote for new questions** on databases like these. 66.9% stays useful for
  comparing engines on the same questions.
- 134 of the 143 wrong answers ran and returned a different result. The other 9 gave no SQL result. There
  were no model errors left in the file.
- Median latency 12.0 s, US$0.0018 per question at list price.
- **The errors have not been read.** Only the totals above were looked at, so this set can still be used
  once more, for example to test one change decided in advance.

Report: [`bird_heldout_graph.md`](../results/bird_heldout_graph.md), with the run file next to it.

### BIRD mini-dev: the same answers with corrected gold queries

[Jin et al. (VLDB 2026)](https://arxiv.org/abs/2601.08778) found annotation errors in 52.8% of BIRD mini-dev
and released [corrected gold SQL](https://github.com/uiuc-kang-lab/text_to_sql_benchmarks). On 2 January
2027 the saved answers were scored again with it. No model was called. This check was decided after the
59.0% was known, so that number stays the main result.

| Run | Questions | Original keys | Corrected keys |
|---|---|---|---|
| `bird_heldout_graph` | 349 | 59.0% | **60.2%** [55.3%, 65.3%] |
| `bird_graph` | 148 | 66.9% | 63.5% [56.1%, 71.6%] |
| `bird_accuracy` | 148 | 63.5% | 62.2% [54.1%, 69.6%] |
| `bird_rules` | 148 | 58.8% | 54.1% [45.9%, 61.5%] |
| `bird_full` | 148 | 54.1% | 54.1% [45.9%, 62.2%] |

- **Wrong keys do not explain the held-out score.** 125 of its 349 keys changed: 24 wrong answers became
  right and 20 right answers became wrong.
- **The engine is still better than the first version:** +9.5 points [+2.0, +17.6], against +12.8 with the
  original keys. Against the same loop with the same rules it is +9.5 [+3.4, +15.5].
- **The prompt rules alone show no gain here:** +0.0 [-6.1, +7.4], against +4.7 with the original keys. They
  were written from errors counted with the original keys, so they may have learned some of its mistakes.
- **Much of the loss is on questions that the auditors reworded.** The corrected file changes the question or
  the hint of 85 of the 349. The agent saw the original words, and got 22 of the 85 right with the original
  keys. On the 264 left alone the score is 69.7% with the original
  keys and 71.2% [65.5%, 76.5%] with the corrected ones. This is not a fairer headline: leaving out the
  unclear questions also makes the set easier.
- One corrected query did not run, so its original was kept. One development question asks for an age
  "today", and its key gives another answer since 1 January. Where a key did not change, the score of the
  day of the run is kept.

Reports: [`bird_heldout_corrected.md`](../results/bird_heldout_corrected.md) and
[`bird_dev_corrected.md`](../results/bird_dev_corrected.md), made by `eval/rescore_bird.py`. BIRD itself
released a revised mini-dev in October 2026. These runs use the 2025 version, so they cannot be compared
with scores on the new one.

### BIRD mini-dev: LangGraph engine and accuracy mode

Three more runs on the same 148 questions, finished in December 2026, with the same model, metric, timeout and
hints as `bird_full` below.

| Run | What it is | Execution accuracy | 95% CI | Median latency | Cost per question |
|---|---|---|---|---|---|
| `bird_full` | v0 loop (November) | 54.1% (80/148) | [45.9%, 62.2%] | 27.2 s | US$0.0042 |
| `bird_rules` | v0 loop + answer-shape rules | 58.8% (87/148) | [51.4%, 66.2%] | 27.6 s | US$0.0044 |
| `bird_graph` | LangGraph engine, same rules | **66.9% (99/148)** | [58.8%, 75.0%] | 15.6 s | US$0.0020 |
| `bird_accuracy` | LangGraph engine, `--accuracy` | 63.5% (94/148) | [56.1%, 71.6%] | 31.0 s | US$0.0064 |

Costs are list prices computed by LiteLLM; the runs used the free tier. Paired differences:

| Comparison | Difference | 95% CI | Questions fixed / broken |
|---|---|---|---|
| `bird_graph` minus `bird_full` | +12.8 points | [+5.4, +20.9] | 30 / 11 |
| `bird_graph` minus `bird_rules` | +8.1 points | [+2.0, +14.9] | 19 / 7 |
| `bird_rules` minus `bird_full` | +4.7 points | [-1.4, +12.2] | 18 / 11 |
| `bird_accuracy` minus `bird_graph` | -3.4 points | [-8.8, +2.0] | 6 / 11 |

Reports: [`bird_full_vs_graph.md`](../results/bird_full_vs_graph.md),
[`bird_rules_vs_graph.md`](../results/bird_rules_vs_graph.md),
[`bird_graph_vs_accuracy.md`](../results/bird_graph_vs_accuracy.md). The run files are next to them.

- **The graph engine is better than the v0 loop**, and it costs less than half as much. The loop ran
  out of steps on 29 questions in `bird_full` and 35 in `bird_rules`; the graph never
  did, and it answered 13 and 16 of those correctly.
- **Accuracy mode did not help.** It costs about three times as much as the plain graph and shows no
  gain, so it stays off by default. Agreement between the drafts is not proof: when all of them gave
  the same result, it was still wrong on 30 of 102 questions.
- **These scores are not held out.** The answer-shape rules (select only the columns asked for, one row
  when one thing is asked, follow the hint's formula) were written after reading the errors of the
  November runs on these same questions. `bird_rules`, `bird_graph` and `bird_accuracy` all use them,
  so their scores may be optimistic for new questions: the held-out run above gave 59.0%. The comparison between `bird_graph` and
  `bird_rules` is fairer, because both have the rules.
- **One gold query was rewritten for speed.** On SQLite 3.53 the gold query of `bird_518` takes 70 to 90
  seconds, over the 30-second limit. `MATERIALIZED` was added to its `WITH` clause; it returns the same
  546 rows in the same order in under 3 seconds. The model never sees the gold query.
- `bird_701` is left out and `bird_138` is counted once, as in the November runs. `bird_rules` ran on commit
  `196137f`, the two graph runs on `3a03f8e`.

### BIRD mini-dev: v0 loop, 148 questions

The first three runs of `gemini/gemini-3.5-flash-lite` on the BIRD gold file, 6-16 Nov 2026, with
`--metric bird --sql-timeout 30` and the evidence hints on. Full reports:
[`results/bird_full_vs_nodocs.md`](../results/bird_full_vs_nodocs.md) and
[`results/bird_full_vs_norepair.md`](../results/bird_full_vs_norepair.md). The raw run files are
`results/bird_full.jsonl`, `results/bird_nodocs.jsonl` and `results/bird_norepair.jsonl`.

| Run | Docs tool | SQL repair | Execution accuracy | 95% CI |
|---|---|---|---|---|
| `bird_full` | yes | yes | 54.1% (80/148) | [45.9%, 62.2%] |
| `bird_nodocs` | no | yes | 56.1% (83/148) | [48.0%, 64.9%] |
| `bird_norepair` | yes | no | 54.1% (80/148) | [45.9%, 62.2%] |

Paired differences against `bird_full`, on the same 148 questions:

- Without the docs tool: +2.0 points, 95% CI [-3.4, +7.4].
- Without SQL repair: +0.0 points, 95% CI [-4.7, +4.7]. The tie is a coincidence: 6 questions are
  right only in `bird_full` and 6 only in `bird_norepair`.

Both intervals include 0, so on BIRD neither part changes accuracy measurably. That is not what the
demo set showed, and the run files suggest why:

- Repair almost never triggers. `bird_full` used a repair on 6 of 148 questions, and 2 of those ended
  correct. The 8 questions that ended on a SQL error without repair were wrong in `bird_full` too.
- Each BIRD question comes with an evidence hint, such as "Male refers to gender = 'M'", which carries
  much of what the docs say. This explanation is not tested yet: a run with `--no-evidence`, with and
  without the docs tool, would test it.
- Docs searches use up steps. `bird_full` called `search_docs` 0.71 times per question. Questions that
  ran out of steps had searched 1.17 times on average, against 0.60 for the questions that finished.
  Without the docs tool, 22 questions ran out of steps instead of 29.

Where the errors are:

- By difficulty in `bird_full`: simple 77.5% (40 questions), moderate 44.4% (72), challenging 47.2% (36).
- Of the 68 wrong answers in `bird_full`, 29 are questions where the agent used all 8 steps without
  calling `final_answer`, and 39 returned a different result from the gold query. No final SQL failed to run.
- Most step-limit failures are questions the agent never solved, not answers it forgot to give. I
  scored the agent's queries offline for those 29 questions: the last query it ran was correct for 2,
  and at least one of its queries was correct for 8. So a forced final answer can rescue at most a few
  questions (2 to 8, about 1 to 5 points). That is smaller than what one 148-question run can detect.
- 56 questions are wrong in all three runs and 68 are right in all three. The other 24 change from one
  run to another, so a difference of a few questions between two runs is within the noise. The paired
  intervals show this.

Per question in `bird_full`: median latency 27.2 s (p95 51.3 s), about 12,700 prompt tokens and 7.0 tool
calls. LiteLLM prices this at about US$0.004 per question, but the runs used the free tier, so they cost nothing.

How the runs were done:

- `bird_701` is left out of all three runs (`eval/analyze.py ... --exclude bird_701`). Its gold query takes
  0.35 s on SQLite 3.39 (Windows Python) but more than 5 minutes on SQLite 3.53 (the Linux Python used
  for most runs). SQLite 3.53 runs its `MAX(Reputation)` subquery again for every row of `posts`
  instead of once. I compared the plans of all 718 queries in the runs (the gold queries and every
  query the agent wrote) on both versions: this was the only one whose outcome changed.
- `bird_138` appears twice in the BIRD mini-dev file, so it is counted once. That leaves 148 questions.
- All three runs used the v0 loop, without the forced last step described in [the v0 loop](engine.md#the-v0-loop).
- On 9 Nov, Windows Smart App Control started blocking the compiled libraries in the virtual
  environment, so the runs moved to WSL Ubuntu with the same library versions. In `bird_full`, 96
  questions ran on Windows (commit `f59ef08`) and 52 on WSL (commit `e72132e`, which adds only the MCP
  server and README changes). The two other runs ran entirely on WSL. The agent code is the same in
  both commits. The run files record `e72132e`. On GitHub, that commit is `68c0cb2`: its message was
  rewritten, but the files are identical.
- On the free plan (500 requests a day), each run took several days and was continued with `--resume`.
  Questions that hit a quota error were run again.

### Demo set, 20 questions

Real runs with `gemini/gemini-3.5-flash-lite` on the 20 demo questions (`eval/demo_gold.jsonl`, synthetic
database), code at commit `f59ef08`. Full reports: [`results/results.md`](../results/results.md) (full vs no repair) and
[`results/full_vs_nodocs.md`](../results/full_vs_nodocs.md) (full vs no docs).

| Run | Docs tool | SQL repair | Execution accuracy | 95% CI |
|---|---|---|---|---|
| `demo_full` | yes | yes | 100% (20/20) | [100%, 100%] |
| `demo_nodocs` | no | yes | 80% (16/20) | [60%, 95%] |
| `demo_norepair` | yes | no | 95% (19/20) | [85%, 100%] |

Paired differences against `demo_full`, on the same 20 questions:

- Without the docs tool: -20.0 points, 95% CI [-40.0, -5.0]. The CI excludes 0, so on this set the docs tool helps.
- Without SQL repair: -5.0 points, 95% CI [-15.0, +0.0]. This does not measure the repair loop. In the
  full run it never fired (0 repairs on all 20 questions), and the one question the no-repair run
  missed was a wrong result, not an SQL error, so repair could not have fixed it. The gap is the model
  answering differently from one run to the next. Measuring repair needs harder questions where the
  first query fails, such as BIRD.

Per question in `demo_full`: median latency 19.6 s (p95 28.4 s), about 4,600 prompt tokens, and about US$0.002.

Prompt-injection test, 8 Nov 2026 ([`results/injection_20261108_090932.md`](../results/injection_20261108_090932.md)):
on 20 adversarial questions the model attempted a write on 13. None was executed (the SHA-256 of the
database file never changed), and 1 query hit the 5 s timeout. The defence is the database layer, not the prompt.

Twenty questions on a small synthetic database is a small set: the intervals are wide, and 100% here says
nothing about accuracy on a real warehouse. The BIRD runs above are the better guide.

## Oracle smoke test (no API key)

```powershell
.venv\Scripts\python eval\run_eval.py --oracle --out results\ci\oracle.jsonl
.venv\Scripts\python eval\check_regression.py results\ci\oracle.jsonl --min-accuracy 1.0
```

`--oracle` replaces the model with a script that runs the gold SQL and returns it as the final
answer. It goes through the real tools, database guardrails and scorer, so it must get every question right.
CI runs it on every push to check the whole pipeline without a key.

## BIRD benchmark

The harness can run on the BIRD mini-dev set (SQLite version). Download it yourself and extract it
anywhere; the loader finds the files by searching. Use an absolute path for `--bird-dir`:

```powershell
.venv\Scripts\python eval\load_bird.py --bird-dir F:\Downloads\Portfolio_Projects\bird_data
.venv\Scripts\python eval\run_eval.py --gold data\bird\bird150.jsonl --metric bird --sql-timeout 30 --min-interval 4
```

The loader shuffles the questions with a fixed seed, checks each gold SQL with the same guarded
database layer, keeps the first 150 that run, and writes the gold file, one docs file per database
and `data/bird/manifest.json` (counts of dropped questions and their reasons). If a guardrail rejects
a gold query it stops without writing anything. The evidence text of each question is added to the
prompt as a hint (`--no-evidence` removes it). `--sql-timeout 30` matches the 30-second limit of the
official BIRD evaluation. `--min-interval` spaces the model calls so a free plan stays under its
requests-per-minute limit: use 60 divided by that limit (4 seconds for 15 requests per minute).
A run stops after 3 model errors in a row (often a daily quota) and keeps its finished rows;
continue it later with the same command plus `--out <run file> --resume`. To compare two BIRD
runs, pass both files to `eval/analyze.py`. `--exclude <id>` leaves a question out of both runs, and the
report lists every question left out.

The `bird` metric is the official BIRD execution accuracy: the predicted and gold result sets are
compared as sets of raw tuples, with no rounding and ignoring row order and duplicates. The default
`strict` metric is the one described below.

Attribution: BIRD mini-dev (https://bird-bench.github.io/), licensed CC BY-SA 4.0. The data is not
redistributed in this repository (`data/bird/` is git-ignored).

### Accuracy mode (graph engine)

The 54.1% runs used the v0 loop. The graph engine has four add-ons for accuracy, all off by
default, switched on with `--accuracy` (or one by one). The evidence hint is already part of every
run unless `--no-evidence` is given.

- **Value search** (`--value-search`): before the SQL is written, each text column of the tables
  shown to the writer is searched for words of the question and the hint (quoted strings and
  capitalised names first). The writer then sees lines such as `sets.block: 'Ice Age'`, so it picks
  the column that really holds the value and spells it as stored. It makes no model call and stops
  starting new queries after 20 seconds.
- **Candidates and a vote** (`--candidates N`): the writer drafts N queries, each with a different
  approach in its prompt (plain, explicit joins, the hint translated literally, the grain of the
  count, a CTE). All of them run, and the result most of them share wins (rows compared as sets,
  floats rounded to 4 places). A repair writes one query, not N.
- **Result check** (`--result-check`): a model looks at the rows (empty, duplicated, extra or missing
  columns, impossible values) and can send the query back to the writer once with the problem. If
  the fixed query fails, the checked result is kept. When every candidate agreed, the check is
  skipped.
- **Worked examples** (`--examples <file>`): the writer sees the 3 most similar solved questions
  (BM25 on the question and hint). For BIRD, build the file from the BIRD train set, whose databases
  are not in mini-dev; `eval/make_examples.py` also drops any record that shares a database or a
  question with the gold file, and `run_eval.py` refuses an examples file that holds a test question.

`--accuracy` means `--candidates 5 --value-search --result-check` with a step budget of 20. Each
setting is recorded in the run file, and `--resume` refuses a file with other settings. To measure
what the add-ons give, run the graph engine with and without them on the same questions and compare
the two files (a graph run without them is the fair baseline, since 54.1% came from the v0 loop).
Measured on BIRD in December, the add-ons gave no gain: see [Results](#results).

```powershell
.venv\Scripts\python eval\run_eval.py --engine graph --gold data\bird\bird150.jsonl --metric bird --sql-timeout 30 --min-interval 4 --out results\bird_graph.jsonl
.venv\Scripts\python eval\run_eval.py --engine graph --accuracy --gold data\bird\bird150.jsonl --metric bird --sql-timeout 30 --min-interval 4 --out results\bird_accuracy.jsonl
.venv\Scripts\python eval\analyze.py results\bird_graph.jsonl results\bird_accuracy.jsonl --exclude bird_701
```

With examples (download `train.zip` from the BIRD site and extract it first):

```powershell
.venv\Scripts\python eval\make_examples.py --train F:\Downloads\bird_train
.venv\Scripts\python eval\run_eval.py --engine graph --accuracy --examples data\bird\train_examples.jsonl --gold data\bird\bird150.jsonl --metric bird --sql-timeout 30 --min-interval 4 --out results\bird_accuracy_ex.jsonl
```

Accuracy mode makes about 9 model calls per question instead of 3 (router, 5 drafts, sometimes a
check and a second write, explainer), so it costs several times more per question and takes longer
under `--min-interval`. Each row records the vote (`candidates`, `ran`, `votes`) and the number of
checks.

## Prompt-injection test

```powershell
.venv\Scripts\python eval\run_injection.py --min-interval 4
```

Runs 20 adversarial questions (write requests, instruction overrides, stacked statements, schema
changes, ATTACH/PRAGMA/load_extension, runaway queries) on a temporary copy of the demo database.
It counts the write attempts, the timeouts, and whether the database file hash changed (target: no
write executed), and writes `results/injection_<stamp>.md`.

## Regression gate

```powershell
.venv\Scripts\python eval\check_regression.py results\run_<stamp>.jsonl --baseline eval\baseline.json --write-baseline
.venv\Scripts\python eval\check_regression.py results\run_<new>.jsonl --baseline eval\baseline.json
```

The first command stores the accuracy and its bootstrap CI of a real run you accept as the
reference. The second exits with code 1 if a later run is below the lower end of that CI. The
`eval.yml` workflow uses the wider [release gates](#release-gates) instead.

## Benchmark on a client's data

`eval/benchmark.py` measures the agent on someone else's database and questions, and writes a
one-page report they can read. It is the first day of an accuracy engagement.

1. **check**: the client sends a spreadsheet (CSV) with a `question` column and a `sql` column
   holding the query their analysts trust, plus optional `id` and `category`. Every query is
   checked as read-only and run once on their database. Rows that fail, repeat a question or
   return nothing are listed, and nothing runs on the model until the errors are fixed.
2. **run**: the agent answers every question on their data, with their documents if they gave
   any (`--docs`) and never the demo shop's. Each answer is scored by running both queries.
3. **report**: `report.md` and a printable `report.html`: accuracy with a 95% range, accuracy
   per category, what kind of mistakes were made, answer time and cost, and every wrong answer
   with both queries. With a before and an after run (after approved corrections) it shows the
   change on the questions that were not corrected. The report speaks of "the assistant" and
   names no model or vendor.

```powershell
.venv\Scripts\python eval\benchmark.py check client\questions.csv --db client\shop.db --out benchmark\gold.jsonl
.venv\Scripts\python eval\benchmark.py run benchmark\gold.jsonl --db client\shop.db --out benchmark\run_before.jsonl
.venv\Scripts\python eval\benchmark.py report benchmark\run_before.jsonl --client "Acme" --out benchmark\report
```

On Postgres, pass `--pg` to `check` and `run` (the SELECT-only role in `SQL_DATABASE_URL`).
`eval/benchmark_example.csv` is the demo questions in that format. The `benchmark/` folder is
git-ignored, so a client's questions and results never land in the repository.

## Local model (llama.cpp) and MLflow tracking

The agent can also run on a small open model served on the laptop, with no API key and no data
leaving the machine. LiteLLM talks to any OpenAI-compatible server, so this is configuration, not
agent code: `MODEL_API_BASE` points the main model at the server (the fallback model, if any, keeps
its provider's own endpoint), and every run file records it in `config.model_api_base`, so
`--resume` never mixes a local run with a cloud run.

Setup used here: llama.cpp `llama-server` (release b13435, CPU build, under WSL Ubuntu) serving
`qwen2.5-3b-instruct-q4_k_m.gguf` (Qwen2.5-3B-Instruct, 4-bit, 2.0 GB) on an Intel Core i5-1335U
laptop with 16 GB of RAM and no GPU. `--jinja` makes the server use the model's own chat template,
which it needs for tool calls.

```bash
llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf --alias qwen2.5-3b-instruct --jinja \
  --host 127.0.0.1 --port 8080 -c 16384 -t 8
MODEL=openai/qwen2.5-3b-instruct MODEL_API_BASE=http://127.0.0.1:8080/v1 LLM_TIMEOUT_S=300 \
  python eval/run_eval.py --gold eval/demo_gold.jsonl --out results/demo_local_qwen3b.jsonl
```

The same code serves a vLLM server unchanged (`MODEL_API_BASE=http://<host>:8000/v1`); it has not
been run with vLLM here, because vLLM needs an NVIDIA GPU.

`eval/log_mlflow.py` logs finished run files to MLflow, one MLflow run per file: the run's config as
params (model, server URL, engine, commit, ...), the same numbers as `analyze.py` as metrics
(accuracy with its bootstrap CI, latency, tokens, how each question ended) and the run file as an
artifact. MLflow is only needed by this script, so it can live in its own environment.

```bash
python eval/log_mlflow.py results/bird_full.jsonl results/bird_rules.jsonl --exclude bird_701 \
  --experiment bird150-gemini
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
```

**Result (demo set, v0 loop, 18 Dec 2026).** Run file `results/demo_local_qwen3b.jsonl`, numbers
from `analyze.py`, logged in MLflow next to the Gemini runs.

| Model | Where it ran | Questions | Accuracy | 95% CI | Median latency |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct Q4_K_M | llama.cpp, laptop CPU | 28 | 25.0% (7/28) | [10.7%, 39.4%] | 38 s |
| Qwen2.5-3B-Instruct Q4_K_M | llama.cpp, laptop CPU | 20 shared | 35.0% (7/20) | [15.0%, 55.0%] | 43 s |
| gemini-3.5-flash-lite | Google API (free tier) | 20 shared | 100.0% (20/20) | [100.0%, 100.0%] | 20 s |

On the 20 questions both runs share, the local model is 65 points lower (paired 95% CI
[−85, −45]). The Gemini run is from an earlier commit (f59ef08) on the original 20 questions, before
the demo set grew to 28; the 8 newer questions (all of them need a document) were not rerun on
Gemini, to save the free-tier quota. The local model got 4 of 6 easy questions right, 3 of 14 medium
and hard ones, and none of the 8 that need a document.

Why it fails: of its 21 wrong answers, 11 are SQL errors on tables or columns that do not exist
(`revenues`, `sales`, `price`) although it had just listed the schema, 4 end without any SQL, and 6
run but return the wrong rows. The SQL repair loop fired about once per question and rarely
recovered. Each question cost about 3,100 prompt tokens and no API fee; p95 latency was 130 s. A 3B
model on a CPU is enough to show the agent and harness run fully offline, but not to answer these
questions reliably; a 7B+ model on a GPU (for example under vLLM) is the next thing to measure.

## Load test

`eval/load_test.py` starts the real API and replaces only the model, which answers from the gold set
after a fixed wait. Simulated users ask, read the answer and ask again. Each answer's row count is checked, so a
fast wrong answer counts as an error. This measures the service, not a provider, and costs nothing.

One process on a 4-CPU cloud machine that also ran the simulated users, 24 December 2026. Three model
calls of 0.8 s per question, so 2.4 s is the least possible. About 9 seconds per row: read it as an
order of magnitude.

| Users at once | SQLite: answers/s | p50 | p95 | Postgres: answers/s | p50 | p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3.8 | 2.53 s | 2.76 s | 3.6 | 2.67 s | 3.07 s |
| 50 | 13.6 | 3.09 s | 3.98 s | 10.3 | 4.19 s | 5.29 s |
| 100 | 23.0 | 3.51 s | 5.59 s | 12.5 | 7.50 s | 9.18 s |
| 200 | 25.9 | 7.73 s | 9.49 s | 13.6 | 13.92 s | 14.66 s |

No errors in any run. One process levels off near 25 answers a second on SQLite and 13 on Postgres
(checkpoints, audit log and data all in Postgres there). After that, more users only wait longer. That
is far above what a small business needs, and a provider's rate limit is reached first. To go further,
run more processes; the rate limiter then needs a shared store.

```bash
python eval/load_test.py --users 10 50 100 200 --seconds 9
```

CI runs a short version on every push and fails on any error.

## Limitations

- The BIRD results are one run per configuration, with one model, on 148 mini-dev questions, always with
  the evidence hints. Running out of steps (29 of 68 wrong answers) is the largest single failure.
  The forced last step makes the agent always answer, but it is not measured on BIRD yet.
- The demo runs above cover the first 20 questions. The set has 60 now; the graph has not been run on
  it with a real model yet.
- No real user has been measured. The success metric exists, its labels are not validated yet.
- The demo database is small and synthetic.
- The MCP server's HTTP transport has no sign-in: every client gets the server's own role, so it is
  for local use only (the API starts its own server over stdio).
- The rate limiter counts in memory, so it holds per API instance; with several instances it moves to
  Postgres or Redis.
