# Case study: an analyst that a small business can trust

## The problem

A shop owner has the data (orders, customers, a few policy documents) and no analyst. Generic chatbots
answer in good prose with numbers nobody can check. The hard part is not getting an answer. It is
knowing when the answer is wrong, and being sure the tool cannot do harm.

## What was built

A question in English or French goes through a LangGraph graph: route it, read the schema, search the
documents, write the SQL, check it, run it read-only, explain the result. The answer carries its query,
its rows, its citations and a warning for any number that is not in the data.

## Decisions, and what they cost

**Safety below the model, not in the prompt.** In the first injection test, on 20 hostile questions, the
model tried to write 13 times. Nothing was written, because the database connection cannot write. That
result set the rule for everything after it: permissions, masking and approvals check the parsed SQL.
The cost is strictness. An analyst cannot filter on an email address, even for a good reason.

**Evaluation before features.** The scorer, the gold questions and the confidence intervals came with the
first version. They paid off by saying no: on 148 BIRD questions, neither the documents tool nor the SQL
repair changed accuracy measurably (54.1%, with intervals that include zero difference). On the demo
shop the documents did matter, 20 right against 16. So the benefit is in business definitions that the
schema does not hold, not in general SQL skill. Later, five drafts with a vote and a result check
cost three times as much and gave no gain (63.5% against 66.9%), so that mode stays off. The last check
was on my own number: on 349 questions the agent had never been tuned on, 66.9% became 59.0%.

**The same path for every client.** The graph reaches the database through this repository's own MCP
server. It costs a few milliseconds per call, and any other MCP client gets the same read-only guard.

**One install per business.** Shared tenancy would be cheaper to host. Separate databases and processes
mean that a mistake in a query check cannot show one client's data to another.

**Rows are limited by the database, totals by the application.** A country manager's limit is a Postgres
policy, because a filter added to generated SQL only has to be forgotten once. Postgres has no rule for
group sizes, so that one is a rewrite of the query. All choices are in [decisions.md](decisions.md).

**Refuse rather than guess.** When a CSV column can be read two ways, the loader says so. When a
documents answer has no real citation, it is replaced by "I could not find this".

## What went wrong

- **29 of the 68 wrong BIRD answers ran out of steps.** A forced final answer was added, then the
  offline analysis showed that it can rescue 2 to 8 questions at most.
- **Quoted function names got past the parser check.** `"current_setting"('...')` was not recognised as a
  call to `current_setting`. The database role was the second layer, and the attack suite written to
  prove the check worked is what found the hole.
- **Masking the output was not enough.** `replace(email, '@', '#')` and whole-row references came out
  unmasked in testing. The policy now refuses any use of a personal column beyond listing and counting,
  and each trick that worked once is a test.
- **The first group-size check had holes.** A made-up id column, a condition in a `LEFT JOIN`, or `ROUND`
  used as a switch could still single out one customer. Blocking tricks one by one did not work, so it was
  rewritten to accept only what it understands.
- **A small local model was not good enough.** Qwen2.5-3B on a laptop CPU got 7 of 28 demo questions right.
  It proves the system runs with no data leaving the machine, not that a 3B model can do the job.

## What is measured, and what is not

Measured: BIRD with Gemini on both engines, with a held-out set for the second, the first 20 demo
questions with Gemini on the first engine, retrieval, the attack suites, row access against a database
without the other rows, and the load test ([evaluation.md](evaluation.md)). Not measured yet: the LangGraph engine with real models on the 60
demo questions, Gemini embeddings, any real client's data, and whether real users are helped. The
[success metric](success-metric.md) for that is built, and its labels still need checking by hand.

## With more time

A pilot with 3 to 5 people and about 200 answers labelled by hand, so that the success metric can be
trusted. After that: a shared rate limiter for several instances, and masking names in free text.
