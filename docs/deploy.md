# Deploy to Cloud Run

The public demo runs the image as one Cloud Run service on the bundled demo shop: SQLite and BM25,
no database to pay for. It scales to zero, so an idle demo costs nothing beyond image storage.

## Once

1. Create a Google Cloud project with billing on, and install the `gcloud` command line.
2. Make an API key for yourself: `python -m analyst_agent.security new-key <name>`.
3. Run the setup. It asks for the Gemini key and the `name:hash` entry, and stores both in Secret
   Manager:

   ```bash
   gcloud auth login
   ./deploy/setup_gcp.sh <project-id> europe-west1
   ```

4. Add the three variables it prints (`GCP_PROJECT`, `GCP_REGION`, `GCP_PROVIDER`) under Settings >
   Secrets and variables > Actions > Variables.
5. Set a budget alert at the link it prints.

GitHub signs in with workload identity federation: Google trusts tokens from this repository only, and
no key is stored. The service itself runs as an identity that can read its two secrets and nothing else.

## Each release

Run **Actions > Deploy**, or push a tag such as `v1.0.0`. The workflow builds the image, deploys it as a
candidate without traffic, asks it a real question (`deploy/smoke_test.py`) and only then sends it the
traffic. If the question fails, the previous version stays live. (The very first deploy has no previous
version, so it takes traffic at once.)

To go back: `gcloud run services update-traffic analyst-agent --region <region> --to-revisions
<revision>=100`.

## What limits the bill

| Limit | Default | Setting |
|---|---|---|
| Questions per visitor and day | 15 | `DEMO_QUERIES_PER_VISITOR` |
| Questions per day, all visitors | 150 | `DEMO_DAILY_CAP` (repository variable) |
| Instances | 1 | `--max-instances` in `deploy.yml` |
| Model calls per question | 14 steps, 3 repairs | `GraphLimits` |

The counters live in memory. That is why there is one instance, and a restart resets them: treat the cap
as a brake, and the budget alert and the provider's own quota as the limit.

`PUBLIC_DEMO=true` lets visitors in without a key. Only use it over demo data.

## With real data

Point the service at a Postgres with pgvector (Cloud SQL, Neon, Supabase), as in `docker-compose.yml`:
run `python -m analyst_agent.pg_setup all` once with the admin URL, then give the service
`DATABASE_URL`, `SQL_DATABASE_URL`, `RAG_DATABASE_URL` and `DOCS_STORE=pgvector` as secrets, and remove
`PUBLIC_DEMO`. If roles are limited to some rows, set the same `ROW_SCOPE_KEY` (a long random text) for
`pg_setup` and for the service, and `ACCESS_RULES_PATH` for the service. Conversations then survive restarts. Keep the database and the service in the same EU
region when the data is personal.
