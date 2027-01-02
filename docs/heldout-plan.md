# Plan for the held-out BIRD run

> **Result, 2 January 2027: 59.0% (206 of 349), 95% CI [53.9%, 63.9%].** Weighted to the difficulty mix of
> the first set: 58.1%. The run followed the rules below, and the errors have not been read. Details are in
> [evaluation.md](evaluation.md). The plan below is unchanged since before the run.

Written on 29 December 2026, before the first question of this run was sent to a model. The 66.9% in
[evaluation.md](evaluation.md) is not held out: three prompt rules were written after reading errors on
the same 148 questions. This run measures the same engine on questions that played no part in building it.

## What is fixed

| Item | Value |
|---|---|
| Questions | 349 of the 500 in BIRD mini-dev: all of them, minus the first set and one repeat |
| Question file | ids in [`eval/bird_heldout_ids.txt`](../eval/bird_heldout_ids.txt), SHA-256 of the full file `51ba023c088ab168a1aa15122b72ba8f8810aedf142f753c8740532c08bfe1d7` |
| Difficulty | 108 simple, 176 moderate, 65 challenging |
| Code | commit `e80ef2c`. For these runs it writes SQL exactly as `3a03f8e` (the 66.9% run) did; the only prompt change is one sentence for the final explanation, after the SQL has run |
| Settings | those of `bird_graph`: `--engine graph --metric bird --sql-timeout 30`, evidence hints on, documents on, accuracy mode off |
| Model | `gemini/gemini-3.5-flash-lite` |

The first set was drawn at random from the same 500, so both sets cover the same 11 databases.

## Rules

1. **One run.** Every question gets one attempt. Only model errors (quota, network, server) are repeated.
2. **No changes until it is finished.** The run script stops if the code or the question file differs
   from the versions above, and it does not show which answers are right.
3. **The main result** is execution accuracy on all 349 questions with its 95% bootstrap interval
   (`eval/analyze.py`). A question without an answer counts as wrong. No question is left out: before the
   run, all 349 gold queries scored as correct through the same pipeline.
4. **It is published whatever it is**, next to the 66.9%.
5. **Also reported:** accuracy per difficulty, and the average weighted to the difficulty mix of the first
   set, because this set has more simple questions (31% against 27%).
6. **The errors stay unread.** Only totals are looked at. Once somebody reads the failures to improve the
   agent, this set stops being held out, and the docs have to say so.

## What it will not show

- Accuracy on new databases: the schemas are the ones the rules were developed on.
- Freedom from contamination: BIRD is public, so the model may have seen it in training.
- The gain over the first version: only the graph engine runs here.

## How to rebuild the question file

```bash
python eval/load_bird.py --bird-dir <dir> --n 500 --exclude-gold data/bird/bird150.jsonl \
    --out data/bird/heldout/bird_heldout.jsonl --docs-dir data/bird/heldout/docs
```

The file holds absolute paths, so its hash is specific to one machine. The ids are not.
