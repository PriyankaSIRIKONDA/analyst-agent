# Security

What each control stops, where it lives, and what it does not cover. The rule behind all of them:
the model is treated as untrusted. No control here is a sentence in a prompt.

| Risk | Control | Code |
|---|---|---|
| The model writes to the database | Parser check, `SELECT`-only database role, read-only transaction, timeout, row cap | `db.py`, `pg_db.py` |
| Someone reads a table that is not theirs | Table permissions per role, checked on the parsed SQL | `policy.py` |
| Personal data reaches the model provider or the traces | Rows, samples, document passages and errors are masked before any model call | `pii.py`, `graph.py` |
| Personal data reaches the wrong person | Masked rows, and queries that would disguise a personal column are refused | `policy.py` |
| A sensitive or expensive query runs unseen | The run stops until another person approves it | `graph.py`, `api.py` |
| Nobody knows who asked what | Audit log in which a changed entry shows | `store.py` |
| A stranger uses the API | Hashed API keys or signed tokens, rate limits, daily caps | `security.py` |

## Signing in

Two ways, which can be used together:

- **API key.** `python -m analyst_agent.security new-key alice manager` prints a key once, and the
  `name:sha256:role` entry for `API_KEYS`. The server only stores the hash.
- **Token (JWT)** from a login service you already have, as `Authorization: Bearer <token>`. Set
  `JWT_JWKS_URL` for public keys (RS256, ES256) or `JWT_SECRET` for HS256, plus `JWT_ISSUER` and
  `JWT_AUDIENCE`. The role comes from the `analyst_role` claim. Expired tokens, other issuers and
  unsigned tokens are refused, and so is a token signed with a different method than the one set.

## Roles

| Role | Personal data in the answer | Approvals | Audit log |
|---|---|---|---|
| `demo` | masked | cannot decide | no |
| `analyst` (default) | masked | cannot decide | no |
| `manager` | shown, after an approval | cannot decide | no |
| `admin` | shown | decides for others | yes |

`ROLES_PATH` points to a JSON file that adds roles or changes these:

```json
{
  "seller": {"tables": ["orders", "products"], "documents": false},
  "finance": {"approval_tables": ["payments"], "approval_cost": 50000}
}
```

The schema that the model sees is cut to the role's tables, and each query is checked again after it
is written.

## Personal data

A column is personal when its name is on the list in `pii.py` (email, phone, address, IBAN and
others), when it is named in `PII_COLUMNS`, or when a sample value looks like an email address, a
phone number, an IBAN or a card number.

Masking the output alone is not enough. `replace(email, '@', '#')` no longer looks like an address,
and `COUNT(*) ... WHERE email LIKE 'a%'` gives an address away one letter at a time. So, for a role
without access, a personal column may be listed (it comes out as `[hidden]`) or counted. Any other use
is refused: filters, joins, sorting, functions, subqueries and whole-row references.
`tests/test_policy.py` holds the list of tricks that were tried.

The model gets the masked rows whatever the role. A manager sees the real values in the table of the
answer, next to a sentence written without them.

## Approvals

`POST /ask` answers 202 when a query needs a human: it returns personal data to a role that may see it,
it reads a table on the role's approval list, or the Postgres planner expects it to cost more than the
role's limit. Nothing has run at that point. The run is saved in the checkpointer.

```
GET  /approvals?status=pending     what waits (your own requests; all of them for an admin)
POST /approvals/{id}/approve       runs exactly the SQL that was shown
POST /approvals/{id}/reject
GET  /approvals/{id}               the requester picks up the answer here
```

Nobody approves their own request, the first decision counts, and the reviewer does not receive the
rows. If the approved query fails, its repaired version is a new query and needs a new approval. With
`DATABASE_URL` empty, runs are kept in memory and a restart expires what was waiting.

## Audit log

Questions, decisions, corrections and refused sign-ins, with who, when, the SQL and the status. Personal
values in the text are masked. If the log cannot be written, the answer is not given.

Every entry stores a hash of itself and of the entry before it, so an edited or deleted entry breaks the
chain:

```bash
python -m analyst_agent.store verify
```

## Usage and budget

`GET /usage` shows an admin the questions and the model cost per user for a month. `MONTHLY_COST_CAP`
stops answering at that many US dollars. Costs come from LiteLLM's price list: a model without a known
price is counted as `unpriced` and does not move the cap, and questions already running when the cap is
reached still finish.

## What this does not cover

- **The question itself goes to the model provider.** If someone types a customer's address into a
  question, the provider receives it. It is masked in the audit log and the traces only.
- **Names are not masked by default.** A shop needs "our best customers" to work. Add the column to
  `PII_COLUMNS` to hide it.
- **Pattern matching misses things.** Free text can hold personal data in a form that no pattern knows.
  Leave such tables out of the role, or grant the database role a view without the column.
- **Conversations are stored in Postgres**, with the rows a manager was allowed to see. Protect that
  database as you protect the source.
- **The audit chain does not notice missing entries at the very end**, and somebody with write access
  to the table and this code could rebuild it. Copy the last hash somewhere else on a schedule if that matters.
- **The MCP server has no roles.** The policy applies to questions asked through the API. Another MCP
  client is limited by the database role only.
