-- Runs once, when the Postgres volume is first created.
-- Roles, schemas and data are created by `python -m analyst_agent.pg_setup all`
-- (the compose `setup` service), which is safe to re-run.
CREATE EXTENSION IF NOT EXISTS vector;
