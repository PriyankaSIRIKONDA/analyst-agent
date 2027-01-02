# Design decisions

The choices that shaped the project: what was picked, what it costs, and what would change the decision.
Written on 1 January 2027 from the code and the results, so the older entries look back.

## 1. Permissions live in the database and in a parser check, never in the prompt

**Instead of:** telling the model which data it may use.
**Why:** in the first injection test the model tried to write 13 times on 20 hostile questions. Nothing
was written, because the connection could not write.
**Cost:** some honest queries are refused.
**Would change it:** nothing. A prompt can be talked around.

## 2. Row access: Postgres row-level security with a signed scope

**The need:** the manager for France sees French orders only.
**Instead of:** (a) adding `WHERE country = 'France'` to the generated SQL, (b) one database login per
person, (c) one view per country.
**Why:** (a) has to be right for every query shape, and one forgotten subquery is a leak. Row-level
security is applied by the database to every scan. (b) and (c) mean database changes for each new person.
The scope travels in a transaction setting. Model SQL could try to change a setting, so the scope is
signed with a key that the query role cannot read. No valid signature, no rows.
**Cost:** Postgres only. SQLite refuses a limited role instead of pretending. Policies slow down large
scans, which has not been measured here.
**Evidence:** `eval/run_row_access.py` compares the answers with those of a database that really holds
nothing else: 96 comparisons, 0 differences.
**Would change it:** a second business. Two businesses get two installs, not a policy.

## 3. Minimum group size: in the application, by rewriting the query

**The need:** marketing sees totals, never one customer. "Revenue by city" gives a person away when a
city has one customer.
**Instead of:** a view or a database extension. Postgres has no built-in rule for group sizes, and
filtering the result afterwards is too late, because the count of people is no longer in it.
**Why:** the parsed query gets `HAVING COUNT(DISTINCT customer_id) >= 5` wherever people become a total,
so the small groups never leave the database.
**Cost:** the strictest part of the project. Everything that is not understood is refused, including
`MIN`, `MAX` and some honest arithmetic.
**Limit:** two allowed totals can be subtracted from each other. See [security.md](security.md).
**Would change it:** publishing figures outside the company. That needs noise (differential privacy).

## 4. A graph with fixed steps instead of a free tool loop

**Why:** in the first version 29 of 148 questions ran out of steps. With fixed steps none did, and the
accuracy rose from 58.8% to 66.9% with the same prompt rules, at less than half the cost. On 349
held-out questions the graph scores 59.0%; the first version was not run on those. With corrected answer
keys the graph still gains 9.5 points over the same rules in the loop.
**Cost:** a question that needs two separate queries does not fit well.
**Would change it:** real users who often ask such questions.

## 5. No vote between several drafts

**Why:** five drafts, a vote and a result check cost three times as much and scored 63.5% against 66.9%.
When all drafts agreed, they were still wrong on 30 of 102 questions.
**Would change it:** a model whose mistakes are less alike.

## 6. Success is read from behaviour, not from a model that grades answers

**Why:** a grading model has the same blind spots as the one that wrote the answer, and it costs a call
per answer. Asking again is a fact.
**Cost:** silent people stay unknown, and 200 hand-made labels are needed before the numbers may be
trusted. See [success-metric.md](success-metric.md).

## 7. One install per business

**Why:** a mistake in a query check cannot show one client's data to another.
**Cost:** more hosting and one update per client.
**Would change it:** dozens of clients.
