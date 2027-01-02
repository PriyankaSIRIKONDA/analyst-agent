# BIRD runs scored with corrected gold queries

Made by `eval/rescore_bird.py`. In brackets: 95% bootstrap intervals.

## All questions

| Run | N | Original keys | Corrected keys | Difference (points) |
|---|---|---|---|---|
| bird_heldout_graph | 349 | 59.0% (206) [53.9%, 63.9%] | 60.2% (210) [55.3%, 65.3%] | +1.1 [-2.6, +4.6] |

## Only questions whose question and hint were not reworded

| Run | N | Original keys | Corrected keys | Difference (points) |
|---|---|---|---|---|
| bird_heldout_graph | 264 | 69.7% (184) [64.0%, 75.4%] | 71.2% (188) [65.5%, 76.5%] | +1.5 [-2.7, +5.7] |

## What changed

| Run | Keys corrected | Wrong became right | Right became wrong | Corrected keys that do not run |
|---|---|---|---|---|
| bird_heldout_graph | 125 | 24 | 20 | 1 |
