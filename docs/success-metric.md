# Did the answer help?

Execution accuracy says whether the SQL was right on questions with a known answer. A shop owner's
questions have no known answer. This page defines success for real use, how it is measured, and how far
the measurement can be trusted today.

**The goal: a correct, easy-to-read answer, without having to ask again.**

## What is counted

Every answer gets one label, from what the person does next. No model is asked for an opinion.

| Label | When | What to fix |
|---|---|---|
| `success` | marked as helpful, or the next question builds on it ("and only for France?") | nothing |
| `correctness_failure` | no answer, marked as wrong, or asked again **and the result changed** | the query: schema notes, definitions, prompt |
| `trust_failure` | marked as not clear, or asked again **and the result is the same** | the presentation: wording, units, chart, sources |
| `unknown` | nothing happened | nothing to conclude. Silence is not success |
| `open` | less than 15 minutes old | wait |

The split between the two failures is the point. Asking again and getting the same number means that the
number was fine and the answer did not convince. More work on the SQL would not help there.

The report gives two shares, each with a 95% interval, over the answers that are no longer open:

- **No sign of a problem**: everything except the two failures. An upper limit, because silent people
  are in it, and some of them gave up.
- **Confirmed**: only `success`. A lower limit.

Questions that are off topic, and questions that wait for a reviewer, are not counted.

## How a repeated question is recognised

A new question is compared with the last 3 questions of the same person, at most 15 minutes old, in this
order:

1. **Duplicate**: the same text within 5 seconds of the last question. Dropped, it is a double click.
2. **Correction**: it says so ("No, I meant 2024", "that's wrong", "je voulais dire").
3. **Rephrase**: the queries have the same *signature*, or nearly the same words (85%) with the same
   numbers, names and limit.
4. **Drill-down**: the same tables and measures, with a filter or a grouping added.
5. Anything else is a new question.

The **signature** of a query is what it asks for, whatever its spelling: tables, measures, filters with
their values, groupings with their time grain, and the limit. `strftime('%Y-%m', d)` and
`date_trunc('month', d)` are both `month(d)`. 2023 and 2024 are different questions.

## When are two results the same?

- Rows are matched on their keys, not on their position. With the same numbers on the wrong countries,
  the results are different.
- Numbers are compared at the precision of the side that shows less: 43.7156 equals 43.72, not 43.79.
- 0.1364 and 13.64 are one result in two units. 3 and 300 are not.
- Another order, an extra column or a table turned on its side is `same_other_shape`. It counts as a
  trust failure: the numbers were right and the shape was not what the person wanted.
- When a result was cut at the row limit, nothing is concluded.

## What is stored

Per answer: the question and its SQL with personal data masked, the role, the route, repairs, errors,
number of rows, citations, unsupported numbers, cost and time. The rows are kept only for the
comparison. They are masked first, left out for roles that see personal data, and cleared by the first
question or report after 15 minutes. An admin reads the report on the page or with `GET /quality`.

```bash
python -m analyst_agent.success report
```

## Can the labels be trusted?

Not yet, and the report says so. What exists today is a regression test: 26 scripted conversations,
written by the author together with the rules, with real query results on the demo shop. The rules give
23 of them the label a person would give. That shows that the code does what it was designed to do. It
says nothing about real people.

```bash
python eval/run_success.py
```

The three known misses:

- *"Who are our 3 oldest customers?"*, then *"..., with the date?"*: one more column is not seen as the
  same question.
- Two years as rows, then *"next to each other"*: another query shape, so another signature.
- *"Revenue for the summer sale"*, then *"How much did we make in July?"*: the same wish in other words
  and another query. Only a person sees that.

All three are missed failures, so the reported share is a little too good.

**Before the labels may replace a person**, about 200 real answers get labelled by hand, and all of these
have to hold:

| Check | Limit | Why |
|---|---|---|
| Precision of `trust_failure` | surely above 90% (lower end of the 95% interval) | calling a wrong number "only badly shown" is the most harmful mistake |
| Recall of `correctness_failure` | at least 90% | the wrong answers are what has to be found |
| Failure rate, program against person | at most 2 points apart | otherwise the trend is not usable |

```bash
python -m analyst_agent.success sample labels.csv       # 200 answers, in random order
python -m analyst_agent.success agreement labels.csv    # fails until every limit holds
```

Whoever labels should fill in `by_hand` before looking at the `automatic` column. The limits were set
before any real conversation was seen.
