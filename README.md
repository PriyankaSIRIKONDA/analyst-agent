# Ask your business data

An AI analyst for a small business. Ask a question in English or French; it finds the right tables
and company documents, writes the SQL, runs it read-only and answers with the numbers, a chart, the
query and the sources.

![The web page answering a question with a chart](docs/screenshot.png)

*The page on the demo shop. The figures and the chart come from the real pipeline; the sentence in
this picture comes from a scripted model.*

## Why trust the answer

- **It cannot change the data.** Each query passes a parser check, then runs as a database role that
  can only `SELECT`, in a read-only transaction with a timeout and a row cap. CI attacks it on every
  push as if the model were fully compromised: 40 hostile queries, 0 breaches.
- **It shows its work.** Every answer comes with its SQL, its rows and the document sections it cites.
  A citation the search did not return is dropped.
- **It flags invented numbers.** Each figure in an answer is looked up in the data it was written
  from. The ones that are not there are shown as a warning.
- **It keeps to your role.** Tables are open or closed per role, personal data is masked before the
  model sees it, sensitive queries wait for another person's approval, and an audit log records who
  asked what. See [docs/security.md](docs/security.md).
- **It keeps to your rows.** The manager for France gets French orders only, and Postgres enforces it.
  Tested against a database that really holds nothing else: 96 comparisons, 0 differences.
- **Totals do not give one person away.** For roles that only need totals, groups of fewer than 5
  people are removed before the data leaves the database.
- **It is measured.** Accuracy comes with a confidence interval, and the failures are published too.

## Use it on your own data

```bash
python -m analyst_agent.onboard files exports/*.csv --out data/acme --docs policies/
```

It reads CSV exports or a Google Sheet, works out types, dates, decimal commas and the links between
tables, and lists what looks wrong. Or point it at a Postgres database with a read-only login. The whole
path, from the first export to a measured accuracy, is in [docs/onboarding.md](docs/onboarding.md).

## Results

| Evaluation | Model | Result |
|---|---|---|
| **BIRD mini-dev, 349 held-out questions on 11 databases** | gemini-3.5-flash-lite, LangGraph engine | **59.0%, 95% CI [53.9%, 63.9%]** |
| BIRD mini-dev, the 148 questions used during development | gemini-3.5-flash-lite, LangGraph engine | 66.9%, 95% CI [58.8%, 75.0%] |
| The same 148 questions, first version | gemini-3.5-flash-lite, v0 loop | 54.1%, 95% CI [45.9%, 62.2%] |
| Demo shop, first 20 questions | gemini-3.5-flash-lite, v0 loop | 20/20 (16/20 without the documents) |
| Demo shop, 28 questions, laptop CPU, offline | Qwen2.5-3B, v0 loop | 7/28 |
| Document retrieval, 18 questions, recall@4 | BM25 and pgvector, no model | 0.94 |
| Row access, 32 queries for 3 sets of countries, Postgres | none | 0 leaks in 96 comparisons |
| Attack suite, SQLite and Postgres | none (scripted, compromised) | 0 breaches in 52 runs |
| Load, one process, 100 users at once | none (scripted, 2.4 s of model time) | p50 3.5 s, p95 5.6 s, 0 errors |
| LangGraph engine, 60 questions, Gemini and Mistral | | not run yet |

**59.0% is the number to expect on new questions.** Three prompt rules were written after reading errors
on the 148 questions, so 66.9% was probably optimistic. The 349 others were never used before, and the
rules of that run were [written down before it started](docs/heldout-plan.md).

**Are the benchmark's own answers right?** Often not: researchers found errors in
[52.8% of these questions](https://arxiv.org/abs/2601.08778). With their corrected answers the held-out
score is 60.2%, so those errors do not explain it. The gain of the LangGraph engine over the first version
holds too: +9.5 points, 95% CI [+2.0, +17.6].

Method, reports and what went wrong: [docs/evaluation.md](docs/evaluation.md). To get the number
again: [docs/reproduce.md](docs/reproduce.md).

## Does it help the person who asks?

A benchmark cannot say. So each answer is followed by what the person does next:

![An answer for a role that only sees totals, with the feedback buttons](docs/answer.png)

*A role that only gets totals about at least 5 people, and the feedback buttons. Real data path, scripted
model.*

- They ask again and the result **changes**: the first answer was wrong. Fix the query.
- They ask again and the result is **the same**: the number was right and the answer was not clear or
  not trusted. Fix the presentation.
- They build on it, or press "Yes": it helped. Silence counts as unknown, not as success.

An admin sees the shares on the page, with the answers to look at. The rules agree with a person on 23 of
26 scripted conversations. They have not been checked with real users yet, and the page says so. Rules,
known misses and the limits for trusting them: [docs/success-metric.md](docs/success-metric.md).

## How it works

```
 question ─► router ─► schema ─► documents ─► SQL writer ─► checker ─► run ─► explainer ─► answer
               │                 (search,      ▲              │  │      │
               │                  rewrite      └── repair ◄───┴──┼──────┘
               │                  once)            (at most 3)   └─ sensitive? a person approves first
               ├─► documents only: answer from the policies, with citations
               └─► off topic: fixed reply
```

A LangGraph graph with a step budget, a timeout and retries per node, and conversations kept in
Postgres. It reaches the data only through this repository's own read-only MCP server, so the same
guards cover any other MCP client. LiteLLM sits in front of the models: changing provider, or using a
different one per step, is a line in `.env`. More in [docs/engine.md](docs/engine.md).

| Layer | Used here |
|---|---|
| Agent | LangGraph, LiteLLM (Gemini, Mistral, Groq, or a local llama.cpp server) |
| Data and documents | Postgres with pgvector, or SQLite with BM25 |
| Tools | MCP server and client |
| API and page | FastAPI, API keys or JWT, roles, rate limits, plain JavaScript |
| Quality | pytest, ruff, execution accuracy, retrieval and attack gates in GitHub Actions |
| Operations | Docker, Cloud Run, Langfuse, MLflow |

## Run it

With Docker (Postgres, pgvector, the demo data and the API):

```bash
cp .env.example .env        # add GEMINI_API_KEY (free from Google AI Studio)
python -m analyst_agent.security new-key me    # put the printed name:hash in API_KEYS
docker compose up --build
```

Open http://localhost:8000 and paste the key, or call the API:

```bash
curl -X POST http://localhost:8000/ask -H 'X-API-Key: <key>' \
  -H 'Content-Type: application/json' -d '{"question": "How many customers live in Germany?"}'
```

Without Docker, on the bundled SQLite copy (on Windows, use `.venv\Scripts\python`):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                                      # no API key needed
uvicorn analyst_agent.api:app
```

A follow-up question sends back the `thread_id` of the answer. Without `API_KEYS` the server refuses
questions; `AUTH_DISABLED=true` is for your own machine only. Each key may ask 10 questions a minute
and 200 a day by default. Every setting is explained in [.env.example](.env.example).

To put it online on Cloud Run: [docs/deploy.md](docs/deploy.md).

## Read more

| Question | Page |
|---|---|
| What was the problem, and what went wrong on the way? | [case-study.md](docs/case-study.md) |
| Why is it built this way, and what does each choice cost? | [decisions.md](docs/decisions.md) |
| Who can see what, and what is not covered? | [security.md](docs/security.md) |
| How good is it, and how is that measured? | [evaluation.md](docs/evaluation.md) |
| Can I get the same number? | [reproduce.md](docs/reproduce.md) |
| How do we know that it helps people? | [success-metric.md](docs/success-metric.md) |
| How does the graph work? | [engine.md](docs/engine.md) |
| How do I put my own data in? | [onboarding.md](docs/onboarding.md) |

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
    security.py API keys (hashed), JWT, per-key rate limits
    access.py   which rows a role may see: rules, signed scope, Postgres policies
    small_groups.py  minimum group size: rewrites or refuses a query
    gate.py     applies the caller's role to every MCP call
    success.py  did the answer help? repeated questions, result matching, labels
    policy.py   roles: tables, personal data, which queries need an approval
    pii.py      finds and masks personal data
    store.py    audit log, approval requests and answers, in SQLite or Postgres
    observability.py  Langfuse tracing, on when its keys are set
    knowledge.py   correction memory: verified queries and rules, approval, matching
    accuracy.py    value search, candidate vote, result check, worked examples (graph add-ons)
    grounding.py   hallucination check: numbers in the answer must be in the data
    onboard.py  a business's CSV files, Google Sheet or Postgres to a working install
    api.py      FastAPI app: the web page, /ask, /approvals, /audit, /usage, /quality, /corrections, /health, /ready
    web/        the page: plain HTML, CSS and JavaScript, no build step
    mcp_server.py  read-only MCP server over the same tools
eval/
    make_demo_db.py   builds data/demo.db (e-commerce, fixed seed)
    demo_gold.jsonl   60 questions with gold SQL (SQLite and Postgres), 16 need a document, 12 in French
    rag_gold.jsonl    18 questions with the document sections that answer them
    run_rag_eval.py   retrieval eval: hit@1, recall@k, MRR (no LLM)
    run_eval.py       runs the agent on a gold file (demo or BIRD), or the oracle smoke test
    score.py          execution match, strict and BIRD metrics
    rescore_bird.py   scores saved BIRD runs again with corrected gold queries (no model)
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
    row_access.jsonl  32 queries; run_row_access.py compares them with a database without hidden rows
    conversations.jsonl  26 scripted conversations; run_success.py checks the success labels
    compare_models.py runs several models on the same questions, one table
    load_test.py      many users at once, scripted model
    check_gates.py    release gates (limits in gates.json)
    check_regression.py  compares a run with eval/baseline.json (or a minimum accuracy)
data/
    demo.db
    access_rules.json, roles.example.json  example of row limits and group size
    docs/       business documents: schema notes, KPI definitions, regions, policies, promotions
deploy/             setup_gcp.sh (one-time Cloud Run setup), smoke_test.py
Dockerfile, docker-compose.yml, .dockerignore
.github/workflows/  ci.yml (tests and gates), eval.yml (real models), deploy.yml (Cloud Run)
tests/              pytest (guardrails, scorer, agent loop with FakeLLM, loader, API, ...)
```
