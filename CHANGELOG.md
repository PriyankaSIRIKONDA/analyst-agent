# Changelog

The 0.x entries are development stages that were not tagged.

## Unreleased

- Row-level access: a role or a token can be limited to some rows, enforced by Postgres (`access.py`).
- Minimum group size: totals about too few people are left out (`small_groups.py`).
- Success metric: feedback buttons, repeated questions, `GET /quality` for admins (`success.py`).
- Changed: the MCP server applies a role to every client, `analyst` by default, so personal columns are
  hidden there too. Start it with `--role` for another one.
- Changed: `MCP_URL` needs `MCP_CALLER_KEY`, the same on both sides.
- Docs: design decisions, success metric, how to reproduce the main result.
- Held-out BIRD result: 59.0% on 349 unused questions, against 66.9% on the development questions.
- `eval/rescore_bird.py` scores saved BIRD runs again with corrected gold queries: 60.2% on the held-out set.

## 1.0.0

- Load a business's CSV files or Google Sheet, and check a Postgres login (`onboard.py`).
- Roles with table permissions, personal data masking, human approval, JWT sign-in, audit log.
- Web page, public demo mode, and a Cloud Run deployment that tests a release before it gets traffic.
- Release gates in CI: attack suite, invented numbers, retrieval, a short load test. Model comparison on 60 questions.
- Usage per user and a monthly cost cap.
- Changed: API keys have a role, `analyst` by default, which sees personal columns as `[hidden]`.
- Fixed: a quoted function name got past the Postgres parser check (the database role still applied).

## 0.4 (December 2026)

- Correction memory with review, client benchmark kit, accuracy mode, local models, MLflow.

## 0.3 (December 2026)

- Postgres behind a parser check and a `SELECT`-only role. Document search with pgvector and citations.

## 0.2 (November 2026)

- LangGraph engine, one model per step, saved conversations, API keys, rate limits, tracing.

## 0.1 (November 2026)

- First agent loop, read-only guardrails, MCP server, evaluation on BIRD and the demo shop.
