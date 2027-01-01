# Onboarding a business

From the first export to an assistant whose accuracy is known. One install serves one business: a
second client gets a second folder and a second process, and nothing is shared between them.

## 1. Load the data

**CSV exports**, one file per table (`,` `;` tab or `|`, any usual encoding):

```bash
python -m analyst_agent.onboard files exports/*.csv --out data/acme --docs policies/
```

**A Google Sheet** that is shared by link, one entry per tab:

```bash
python -m analyst_agent.onboard sheet "orders=https://docs.google.com/spreadsheets/d/..." --out data/acme
```

**A Postgres database.** Put the login in `.env`, never in a chat or on the command line, then check it:

```bash
# .env:  SQL_DATABASE_URL=postgresql://analyst_reader:...@host:5432/db   SQL_SCHEMA=public
python -m analyst_agent.onboard check-postgres
```

It fails if the login can write, and prints the three SQL lines that create a read-only one.

An Excel workbook has to be saved as CSV first, one file per sheet.

## 2. Read the report

The command prints every table with its types, keys and links, the columns it takes for personal data,
and a warning for each doubt:

- `'1,234' was read as 1234`: one thousand, or 1.234? The other rows did not settle it.
- `dates like '01/02/2024' were read day first`: no value above 12 proves it.
- `3 of 812 values are not numbers`: a few cells turned an amount into text.
- `12 of 400 values do not exist in customers`: joins will drop those orders.

Codes such as `00123` stay text. Fix the export and run it again with `--replace`. The old database
stays in place until the new one is complete, and your documents are never overwritten.

## 3. Explain the business

Fill in `data/acme/docs/about_this_data.md`. What counts as revenue, which status means cancelled, what
"active" means: on the demo shop, taking the documents away dropped the score from 20 to 16 right
answers out of 20.

Then put the printed lines in `.env`, start the API, and make one key per person:

```bash
python -m analyst_agent.security new-key alice analyst
uvicorn analyst_agent.api:app
```

Roles, table permissions and approvals are in [security.md](security.md), and so are limits to some rows
(on Postgres) and the minimum group size. In Docker, mount the folder
instead of building it into the image:

```bash
docker run --env-file .env -v "$PWD/data/acme:/app/data/acme:ro" -v acme-state:/app/state \
  -e KNOWLEDGE_PATH=/app/state/knowledge.db -e APP_DB_PATH=/app/state/app.db -p 8000:8000 analyst-agent
```

## 4. Measure before anyone relies on it

Collect 30 to 50 real questions with a query somebody trusts, as a CSV with the columns `question` and
`sql`:

```bash
python eval/benchmark.py check questions.csv --db data/acme/data.db --out benchmark/gold.jsonl
python eval/benchmark.py run benchmark/gold.jsonl --db data/acme/data.db --docs data/acme/docs \
  --out benchmark/run_before.jsonl
python eval/benchmark.py report benchmark/run_before.jsonl --client "Acme" --out benchmark/report
```

The report gives the accuracy with its range, the kind of mistakes and every wrong answer. Fix the
glossary, or approve corrections ([engine.md](engine.md#correction-memory)), and measure again on
questions that were not corrected.

## 5. Run it

- `GET /quality`, or the page with an admin key, shows how many answers had a problem
  ([success-metric.md](success-metric.md)). Read the failures every week at first.
- `GET /usage` shows questions and cost per user. `MONTHLY_COST_CAP` puts a ceiling on the month.
- `python -m analyst_agent.store verify` checks the audit log.
- To refresh from new exports, run step 1 again with `--replace` and restart.
- To remove a client, stop its process and delete its folder and its state volume.
