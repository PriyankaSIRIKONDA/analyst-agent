# Changelog

The 0.x entries are development stages that were not tagged.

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
