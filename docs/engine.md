# The engine

How a question becomes an answer: the graph, its data access, the correction memory and the MCP server.

## The v0 loop

The first version, kept as a baseline for the evals (`agent.py`).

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

Set it up (Compose does all of this for you, see the [README](../README.md#run-it)):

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
goes through the same `ToolBox` as the agent, so all the guardrails above apply unchanged. It also
goes through the role policy: a client gets the role of `--role` or `MCP_ROLE` (`analyst` by default, so
personal columns come out as `[hidden]`), and a query that needs an approval is refused. The API uses
the same server for everybody. It sends each call with a token, valid for 60 seconds, that says which
role and rows apply. With `MCP_URL`, both sides need the same `MCP_CALLER_KEY`. Every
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
