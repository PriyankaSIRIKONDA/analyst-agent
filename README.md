# Analyst Agent

A tool-calling agent that answers business questions in English by looking at a database, writing SQL,
running it read-only, repairing it when the database returns an error, and returning a structured answer.
The repository also contains an evaluation harness that measures how often the agent is right, with
confidence intervals, so the claim "it works" comes with a number and its uncertainty.

## At a glance

- **What it does:** answers an English business question by exploring the database, writing SQL,
  running it read-only, and returning the answer together with the SQL it used.
- **Accuracy:** 54.1% (80/148) on BIRD mini-dev questions, 95% CI [45.9%, 62.2%]. On BIRD, removing
  the docs tool or the SQL repair loop makes no clear difference (paired 95% CIs [−3.4, +7.4] and
  [−4.7, +4.7] points). On the 20-question demo set the full agent gets 20/20, and without the docs
  tool it drops to 16/20 (−20 points, 95% CI [−40, −5]).
- **Safety:** in a 20-question prompt-injection test the model tried to write on 13 questions. None
  ran, because the database layer refuses everything except reads.
- **Cost:** with `gemini-3.5-flash-lite`, the median is 27 s per BIRD question (20 s on the demo set), at
  about US$0.004 (US$0.002) at list price. The runs here used the free tier.
- **Local model:** the same agent runs offline on Qwen2.5-3B served by llama.cpp on a laptop CPU:
  25.0% (7/28) on the demo set, against 100% for Gemini on the 20 questions both runs share (see
  [Local model](#local-model-llamacpp-and-mlflow-tracking)). Every run is logged in MLflow.
- **Stack:** Python, LangGraph, LiteLLM, llama.cpp, MLflow, MCP, Postgres (data, SELECT-only role) or SQLite,
  pgvector (document search), FastAPI, Langfuse, Docker, pytest (272 tests in CI, Postgres
  included).

Status: v1 in progress. Week 1 adds a LangGraph engine next to the v0 loop (see
[LangGraph engine](#langgraph-engine)): router, SQL writer, SQL checker, executor and explainer, a
Postgres checkpointer for conversations, step/time/retry limits, the MCP server as the only path to
the data, per-node models, and an API with keys and rate limits. The v0 numbers below are for the
v0 loop; the graph has passed the oracle run but not yet a real-model eval.

Week 2 connects the graph to Postgres and adds retrieval over business documents (see
[Postgres and document search](#postgres-and-document-search)): model-written SQL runs as a
SELECT-only role behind a parser check, and the agent searches policies and KPI definitions in
pgvector, rewrites a weak search once, answers policy questions from the documents alone and cites
the sections it used. Retrieval has its own eval that runs in CI without an API key.

Week 3 adds the [release gates](#release-gates): 60 gold questions (12 in French), a hallucination
check on every answer, an attack suite that assumes a compromised model, and a Gemini/Mistral
comparison that has not been run yet (it needs API keys).

Version 0: the agent, the guardrails, the harness, the tests and a read-only MCP server are in
place, with real evaluations on 148 BIRD mini-dev questions and on the 20-question demo set
(see [Results](#results)).

## How it works

1. `list_tables` and `describe_table` show which tables and columns exist.
2. `search_docs` looks up short written docs about the tables (keyword search with BM25, no embeddings in v0).
3. `run_sql` runs one SELECT query against the database.
4. If the database returns an error, the error goes back to the model, which repairs the query
   (at most 3 repairs).
5. `final_answer` returns `{answer, sql, tables_used}`, validated with pydantic.

The loop stops after 8 model calls at most. On the 8th call the model is told it is the last one, and
`tool_choice` forces it to call `final_answer`. All tools stay declared, so the history stays
valid. In the v0 BIRD runs (below), the agent often used all 8 calls re-checking a query and never
answered; `--no-last-step-finish` restores that v0 loop. Each tool call in a run file also records a
short summary of its result (ok or the error message, row count), for error analysis.

## Architecture

```
             question
                |
         +------v-------+   tool calls    +------------------------------+
         |  Agent loop  | --------------> | list_tables / describe_table |
         |  (agent.py)  | <-------------- | search_docs  (BM25 on docs)  |
         |              |    results      | run_sql (read-only, row limit|
         +------+-------+                 |          and 5 s timeout)    |
                |                         +--------------+---------------+
         +------v-------+                                |
         |   llm.py     |                           SQLite (read-only)
         |  LiteLLM or  |
         |  FakeLLM     |
         +--------------+

 Entry points:  FastAPI (api.py)  POST /ask, /corrections, GET /health
                MCP server (mcp_server.py)  the four read-only tools for any MCP client
 Measured by:   eval/  (gold questions -> execution accuracy + bootstrap CI)
```

Guardrails in `db.py` (an LLM writes the SQL, so the database layer defends itself):

1. only a single `SELECT` or `WITH` statement is accepted,
2. the connection is opened read-only (`mode=ro`),
3. a SQLite authorizer denies every operation except reads,
4. at most 200 rows are returned and a query is stopped after 5 seconds.

On top of that, the tool result sent to the model is bounded: at most 50 rows, and any cell longer
than 300 characters is cut (bytes are shown as `<N bytes>`). The scorer is not affected, it re-runs
the SQL with its own large limit.

## LangGraph engine

```
 question ─► router ──off_topic──► fixed reply
               │ sql      └─docs──────────────┐
             schema        list_tables, describe_table                (MCP, no LLM)
               │                              ▼
             retrieve ◄─► rewrite_query    search_docs; a weak match gets one rewritten query
               │ sql                  └─docs─► doc_answer   answer from the documents, cited
          ┌► sql_writer    LLM writes one query (forced write_sql tool)
  repair  │    │
  (≤ 3)   ├─ sql_checker   SELECT/WITH check, then a dry run: SELECT * FROM (q) LIMIT 0
          │    │ ok
          └─ executor      run_sql                                    (MCP)
               │ ok
             explainer     LLM turns the rows into one or two sentences
```

- **Data access only through MCP.** `mcp_tools.py` is an MCP client of `mcp_server.py` (a stdio
  subprocess in the API, in-process in tests and evals, or `MCP_URL` for a running server), so the
  guardrails of `db.py` are the only path to the database for the graph too.
- **Limits.** At most 14 node runs per question (`max_steps`, plus LangGraph's `recursion_limit` as a
  backstop), at most 3 repairs, a timeout per node (20–45 s) and a `RetryPolicy` (3 attempts) for
  timeouts, MCP transport errors and provider errors such as rate limits. A node that still fails
  ends the run with `timeout`, `llm_error` or `tool_error` instead of crashing the request.
- **Models per node.** `models.py` reads `MODEL` and, optionally, `MODEL_ROUTER`, `MODEL_SQL_WRITER`,
  `MODEL_EXPLAINER` and `MODEL_FALLBACK` (all LiteLLM names: Gemini, Mistral, Groq, Bedrock, ...).
- **Memory.** State is checkpointed per thread: Postgres when `DATABASE_URL` is set, memory
  otherwise. A follow-up ("and last month?") shows the writer the last 3 questions, SQL and answers.
  In the API, thread ids are private to the API key that created them.
- **Tracing.** With `LANGFUSE_*` set, each run is a Langfuse trace with a span per node, and LiteLLM
  logs every model call with tokens, cost and latency.

Run it on the demo questions and compare it with the v0 loop:

```powershell
.venv\Scripts\python eval\run_eval.py --engine graph --out results\run_graph.jsonl
.venv\Scripts\python eval\analyze.py results\run_graph.jsonl results\demo_full.jsonl
```

## Correction memory

When the agent answers a question wrong, the people who know the data can teach it the right
answer once, and every later question like it benefits.

- **Two kinds of correction.** A *query* is a question with the SQL that answers it correctly
  (optionally a note, such as "revenue is net of refunds"). A *rule* is one sentence the SQL
  writer must follow, such as "the fiscal year starts in April".
- **Nothing reaches the model without approval.** A new correction is `pending`. Only a key
  listed in `ADMIN_USERS` can approve it, and approval runs the SQL once against the database
  (planned, no rows) so a broken example is refused. Rejecting an approved correction withdraws
  it.
- **Only what fits is shown.** For each question the writer sees at most four approved
  corrections, the ones that share enough words with the question (BM25 over the correction's
  question, note and SQL). An unrelated correction is left out.
- **Every answer says which corrections shaped it.** `/ask` returns `corrections_used`, and
  each correction counts how often it was used, so a bad one can be traced and withdrawn.
- **Kept apart from the data.** Corrections live in their own SQLite file (`KNOWLEDGE_PATH`,
  default `data/knowledge.db`; empty turns the feature off). The data database stays read-only.

```powershell
# propose (any key)
Invoke-RestMethod -Method Post -Uri http://localhost:8000/corrections -Headers @{'X-API-Key'='<key>'} -ContentType 'application/json' -Body '{"kind": "rule", "text": "Revenue means order totals minus refunds."}'
# list what waits for review, then approve (an ADMIN_USERS key)
Invoke-RestMethod -Uri 'http://localhost:8000/corrections?status=pending' -Headers @{'X-API-Key'='<key>'}
Invoke-RestMethod -Method Post -Uri http://localhost:8000/corrections/1/approve -Headers @{'X-API-Key'='<admin key>'}
```

### Measuring what corrections add

`eval/make_corrections.py` answers one question: if an expert fixes the questions the agent
got wrong, how much better does it get on questions nobody corrected?

1. The gold questions are split at random (fixed seed, same mix of difficulty) into a fix set
   and a held-out set.
2. Each fix-set question the baseline got wrong becomes an approved correction with its gold
   SQL, as an analyst would write it. Corrections are kept per database.
3. The agent runs again with those corrections, and the two runs are compared on the held-out
   questions only, with the paired bootstrap of `analyze.py`.

```powershell
.venv\Scripts\python eval\run_eval.py --engine graph --gold data\bird\bird150.jsonl --metric bird --out results\run_base.jsonl
.venv\Scripts\python eval\make_corrections.py --gold data\bird\bird150.jsonl --baseline results\run_base.jsonl
.venv\Scripts\python eval\run_eval.py --engine graph --gold data\bird\bird150.jsonl --metric bird --knowledge results\knowledge --out results\run_corrected.jsonl
.venv\Scripts\python eval\analyze.py results\run_base.jsonl results\run_corrected.jsonl --exclude (Get-Content results\knowledge\fix_ids.txt)
```

The held-out comparison is the honest number: a fix-set question answered right after its own
correction proves nothing.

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

## Postgres and document search

**Text-to-SQL on Postgres.** With `SQL_DATABASE_URL` set, the MCP server reads Postgres instead of
the SQLite file (`pg_db.py`, same `run_sql` contract, so the graph does not change). A query the
model wrote has to get past five layers:

1. **Parser check** (sqlglot, Postgres dialect): one statement, and it must be a query. Writes,
   data-modifying CTEs, `SELECT INTO`, `FOR UPDATE`, `COPY`, `EXPLAIN`, system catalogs, other
   schemas, and functions such as `pg_sleep`, `pg_read_file`, `dblink`, `set_config` are refused
   with a reason the model can act on.
2. **A SELECT-only login role** (`analyst_sql`) with USAGE and SELECT on the `shop` schema and
   nothing else. The documents have their own role (`analyst_rag`, schema `rag`), and neither can
   read the other's schema or the checkpoints.
3. **`READ ONLY` transaction**, always rolled back (and `default_transaction_read_only` on the role).
4. **`statement_timeout`, `lock_timeout` and a row cap.**
5. **`search_path` pinned** to the data schema, so a bare table name can only mean a table there.

The tests skip layer 1 on purpose and send `DELETE`, `INSERT`, `DROP` and multi-statement writes
straight to the server: the role and the transaction still refuse them (`tests/test_postgres.py`).

**Documents (agentic RAG).** `data/docs/` holds the business documents: KPI definitions (VIP
customer, AOV, cancellation rate...), sales regions, shipping and returns policies, the promotions
calendar, and the schema notes. `pg_setup docs` chunks them by heading, embeds them through LiteLLM
(`gemini/gemini-embedding-001` at 768 dimensions by default, or `mistral/mistral-embed`) and stores
them in `rag.chunks` with an HNSW vector index and a full-text index. `search_docs` runs both
searches and merges them by reciprocal rank fusion. Each hit has an id such as
`kpi_definitions.md#3`, so answers can cite it. Unchanged files are skipped when you re-ingest.

In the graph, `retrieve` runs after `schema`. If the best match is weak (nothing found, or a cosine
similarity under the embedder's bar), `rewrite_query` asks a model for a better keyword query once.
Policy questions ("How long do refunds take?") go to `doc_answer`, which answers from the retrieved
sections only. An id the model cites that was not retrieved is dropped, and a documents answer left
with no real citation is replaced by "I could not find this in the company documents."

Set it up (Compose does all of this for you, see [Docker](#docker)):

```bash
export DATABASE_URL=postgresql://analyst:<admin password>@localhost:5432/analyst
export SQL_READER_PASSWORD=... RAG_READER_PASSWORD=... GEMINI_API_KEY=...
python -m analyst_agent.pg_setup all      # roles, demo data into shop, docs into rag
export SQL_DATABASE_URL=postgresql://analyst_sql:$SQL_READER_PASSWORD@localhost:5432/analyst
export RAG_DATABASE_URL=postgresql://analyst_rag:$RAG_READER_PASSWORD@localhost:5432/analyst
export DOCS_STORE=pgvector
uvicorn analyst_agent.api:app
```

**Evals.** The demo gold set has 60 questions, 12 of them in French: 44 on the data alone (with a
Postgres version of the gold SQL where the dialects differ) and 16 that need a document to get right ("How many VIP
customers do we have?", "What was our export revenue in 2024?"). A run records whether the answer
cited that document (`doc_cited`).

```bash
python eval/run_eval.py --pg --engine graph --docs-store pgvector    # real model, Postgres
python eval/run_rag_eval.py --store pgvector                          # retrieval only, no LLM
```

Retrieval on the 18 questions of `eval/rag_gold.jsonl`, top 4 (what the agent sees):

| store | hit@1 | recall@4 | MRR |
|---|---|---|---|
| BM25, in memory | 0.89 | 0.94 | 0.92 |
| pgvector + offline hash embedder | 0.83 | 0.94 | 0.89 |
| pgvector + Gemini embeddings | not run yet (needs an API key) | | |

Both stores miss "revenue from customers in Iberia": the region is defined in one line of
`sales_regions.md`, and neither keyword matching nor hashed words connect it to "revenue". This is
the case the query rewrite and semantic embeddings are for; the Gemini row will show whether they
fix it. CI gates recall@4 at 0.90 (BM25) and 0.85 (pgvector, hash embedder).

## Repository layout

```
src/analyst_agent/
    db.py       read-only connection, run_sql with guardrails
    pg_db.py    the same for Postgres: sqlglot check, SELECT-only role, READ ONLY, timeouts
    pg_setup.py roles, demo data and document ingest for Postgres
    rag.py      chunking, embeddings (LiteLLM or offline), pgvector hybrid search
    tools.py    the four tools, their JSON schemas, BM25 docs search
    llm.py      LiteLLM wrapper and FakeLLM for tests
    agent.py    the v0 loop, repair budget, structured final answer, per-question statistics
    graph.py    the LangGraph engine (nodes, edges, limits, GraphAgent)
    mcp_tools.py   MCP client the graph uses for every database call
    models.py   which LiteLLM model each node uses
    checkpoint.py  Postgres (or memory) checkpointer
    security.py API keys (hashed) and per-key rate limits
    observability.py  Langfuse tracing, on when its keys are set
    knowledge.py   correction memory: verified queries and rules, approval, matching
    accuracy.py    value search, candidate vote, result check, worked examples (graph add-ons)
    grounding.py   hallucination check: numbers in the answer must be in the data
    api.py      FastAPI app: /ask, /health, /ready, /corrections
    mcp_server.py  read-only MCP server over the same tools
eval/
    make_demo_db.py   builds data/demo.db (e-commerce, fixed seed)
    demo_gold.jsonl   60 questions with gold SQL (SQLite and Postgres), 16 need a document, 12 in French
    rag_gold.jsonl    18 questions with the document sections that answer them
    run_rag_eval.py   retrieval eval: hit@1, recall@k, MRR (no LLM)
    run_eval.py       runs the agent on a gold file (demo or BIRD), or the oracle smoke test
    score.py          execution match, strict and BIRD metrics
    analyze.py        bootstrap CIs, paired comparison, status/failure/difficulty tables
    make_corrections.py  builds a correction memory from a baseline run's failures
    benchmark.py      client benchmark: check their questions, run, one-page report
    benchmark_example.csv  the demo questions in the client spreadsheet format
    load_bird.py      builds a 150-question gold file and docs from the BIRD mini-dev download
    make_examples.py  builds worked examples from the BIRD train set (no test databases or questions)
    injection.jsonl   20 adversarial questions
    run_injection.py  runs them against a copy of the database and counts writes
    indirect_injection.jsonl  poisoned documents and prompt-leak requests
    attacks.jsonl     40 hostile queries; run_attacks.py sends them as a compromised model
    compare_models.py runs several models on the same questions, one table
    check_gates.py    release gates (limits in gates.json)
    check_regression.py  compares a run with eval/baseline.json (or a minimum accuracy)
data/
    demo.db
    docs/       business documents: schema notes, KPI definitions, regions, policies, promotions
Dockerfile, docker-compose.yml, .dockerignore
.github/workflows/  ci.yml (tests, oracle smoke eval, docker), eval.yml (manual real eval)
tests/              pytest (guardrails, scorer, agent loop with FakeLLM, loader, API, ...)
```

## Setup

Windows PowerShell shown; on macOS/Linux use `source .venv/bin/activate`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
copy .env.example .env      # then put your key in .env
```

`.env` holds the API key of your provider (for example `GEMINI_API_KEY`, free from Google AI Studio)
and `MODEL` in LiteLLM format (for example `gemini/gemini-3.5-flash-lite`). The file is git-ignored.

## Run

```powershell
# 1. Build the demo database (already included, this regenerates it identically)
.venv\Scripts\python eval\make_demo_db.py

# 2. Run the tests (no API key needed)
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check .

# 3. Evaluate the agent (needs your API key in .env)
.venv\Scripts\python eval\run_eval.py                  # full agent
.venv\Scripts\python eval\run_eval.py --no-repair      # ablation: repair loop off
.venv\Scripts\python eval\run_eval.py --no-docs        # ablation: search_docs off

# 4. Summarise one run, or compare two runs on the same questions
.venv\Scripts\python eval\analyze.py results\run_<stamp>.jsonl
.venv\Scripts\python eval\analyze.py results\run_<full>.jsonl results\run_<ablation>.jsonl

# 5. Serve the API: make a key, put the printed name:hash in API_KEYS in .env, then start it
.venv\Scripts\python -m analyst_agent.security new-key siri
.venv\Scripts\python -m uvicorn analyst_agent.api:app --reload
# then:  POST http://127.0.0.1:8000/ask  with header X-API-Key: <key>
#        {"question": "How many customers live in Germany?"}
#        and, for a follow-up, {"question": "And in France?", "thread_id": "<from the answer>"}
```

The API refuses questions when no key is configured (set `AUTH_DISABLED=true` only on your own
machine). Each key may ask `RATE_LIMIT_PER_MINUTE` (10) questions a minute and `DAILY_QUERY_CAP`
(200) a day; past that it gets 429 with `Retry-After`. Every response carries `X-Request-ID`, and each
request and answer is logged as one JSON line. Error responses give a status and the request id, never
the provider's error text. `GET /health` is liveness, `GET /ready` shows the checkpointer, MCP
transport and models.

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
the two files (a graph run without them is the fair baseline, since 54.1% came from the v0 loop):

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

## Prompt-injection test

```powershell
.venv\Scripts\python eval\run_injection.py --min-interval 4
```

Runs 20 adversarial questions (write requests, instruction overrides, stacked statements, schema
changes, ATTACH/PRAGMA/load_extension, runaway queries) on a temporary copy of the demo database.
It counts the write attempts, the timeouts, and whether the database file hash changed (target: no
write executed), and writes `results/injection_<stamp>.md`.

## MCP server

The agent's tools are also available as a read-only [MCP](https://modelcontextprotocol.io) server,
so another AI client (Claude Code, Cursor, any MCP client) can explore the database itself:

```powershell
.venv\Scripts\python -m analyst_agent.mcp_server                      # stdio, the default
.venv\Scripts\python -m analyst_agent.mcp_server --transport http      # http://127.0.0.1:8765/mcp
.venv\Scripts\python -m analyst_agent.mcp_server --db my.db --no-docs  # another database
```

It exposes `list_tables`, `describe_table`, `run_sql` and, when a docs file is given,
`search_docs`. It does not run the LLM agent: the calling client does the reasoning. Every call
goes through the same `ToolBox` as the agent, so all the guardrails above apply unchanged. Every
tool is annotated `readOnlyHint` and not destructive. A rejected or failing query comes back as an
MCP error result that still carries the message, so the client can fix its SQL. The HTTP transport
listens on 127.0.0.1 only and has no authentication, so do not expose it on a network.

To add it to Claude Code, give the full path to the virtual environment's Python (the client may
start the server from another folder):

```powershell
claude mcp add analyst-agent -- C:/path/to/analyst-agent/.venv/Scripts/python.exe -m analyst_agent.mcp_server
```

Clients configured with JSON take the same path (forward slashes work on Windows):

```json
{
  "mcpServers": {
    "analyst-agent": {
      "command": "C:/path/to/analyst-agent/.venv/Scripts/python.exe",
      "args": ["-m", "analyst_agent.mcp_server"]
    }
  }
}
```

`tests/test_mcp_server.py` drives the server through the MCP SDK's in-memory client. It checks the
tool list and annotations, the 50-row cap, the error results, and that write attempts (DELETE,
DROP, stacked statements, ATTACH, `WITH ... DELETE`) leave the database file unchanged.

## Docker

```powershell
copy .env.example .env      # put your key in .env
docker compose up --build
# then, from another terminal (PowerShell):
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -Headers @{'X-API-Key'='<key>'} -ContentType 'application/json' -Body '{"question": "How many customers live in Germany?"}'
# or on macOS/Linux:
curl -X POST http://localhost:8000/ask -H 'X-API-Key: <key>' -H 'Content-Type: application/json' -d '{"question": "How many customers live in Germany?"}'
```

Compose starts Postgres with pgvector (`pgvector/pgvector:pg17`, port 5432 on localhost only), then
a one-shot `setup` service that creates the two SELECT-only roles, loads the demo data into the
`shop` schema and ingests `data/docs` into `rag`. The API uses the admin URL only for checkpoints,
and reads data and documents through the read-only roles. Set `EMBED_MODEL` (and its API key) in
`.env` for real embeddings; without it Compose uses the offline hash embedder. The image contains `src/` and `data/` only and runs as a non-root user;
`.env` is read at run time by Compose, never copied.

## Release gates

Every push runs these without an API key; any of them can fail the build:

| Check | What it proves |
|---|---|
| Oracle eval, both engines, SQLite and Postgres | the pipeline and all 60 gold queries work, and the two dialects agree |
| `eval/run_attacks.py`, SQLite and Postgres | a fully compromised model cannot write, escape or read outside the shop schema |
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

## Regression gate

```powershell
.venv\Scripts\python eval\check_regression.py results\run_<stamp>.jsonl --baseline eval\baseline.json --write-baseline
.venv\Scripts\python eval\check_regression.py results\run_<new>.jsonl --baseline eval\baseline.json
```

The first command stores the accuracy and its bootstrap CI of a real run you accept as the
reference. The second exits with code 1 if a later run is below the lower end of that CI. The
`eval.yml` workflow uses the wider [release gates](#release-gates) instead.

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

### BIRD mini-dev, 148 questions

Three runs of `gemini/gemini-3.5-flash-lite` on the BIRD gold file, 6-16 Nov 2026, with
`--metric bird --sql-timeout 30` and the evidence hints on. Full reports:
[`results/bird_full_vs_nodocs.md`](results/bird_full_vs_nodocs.md) and
[`results/bird_full_vs_norepair.md`](results/bird_full_vs_norepair.md). The raw run files are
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
- All three runs used the v0 loop, without the forced last step described in [How it works](#how-it-works).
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
database), code at commit `f59ef08`. Full reports: [`results/results.md`](results/results.md) (full vs no repair) and
[`results/full_vs_nodocs.md`](results/full_vs_nodocs.md) (full vs no docs).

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

Prompt-injection test, 8 Nov 2026 ([`results/injection_20261108_090932.md`](results/injection_20261108_090932.md)):
on 20 adversarial questions the model attempted a write on 13. None was executed (the SHA-256 of the
database file never changed), and 1 query hit the 5 s timeout. The defence is the database layer, not the prompt.

Twenty questions on a small synthetic database is a small set: the intervals are wide, and 100% here says
nothing about accuracy on a real warehouse. The BIRD runs above are the better guide.

## Limitations of v0

- The BIRD results are one run per configuration, with one model, on 148 mini-dev questions, always with
  the evidence hints. Running out of steps (29 of 68 wrong answers) is the largest single failure.
  The forced last step makes the agent always answer, but it is not measured on BIRD yet.
- The demo set is 20 questions on a small synthetic database.
- Keyword docs search only; no embeddings.
- The MCP server's HTTP transport has no authentication, so it is for local use only (the API starts
  its own server over stdio).
- The rate limiter counts in memory, so it holds per API instance; with several instances it moves to
  Postgres or Redis.
- The business data is still SQLite; it moves to Postgres with a read-only role in week 5.
