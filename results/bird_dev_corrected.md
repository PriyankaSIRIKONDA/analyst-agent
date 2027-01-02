# BIRD runs scored with corrected gold queries

Made by `eval/rescore_bird.py`. In brackets: 95% bootstrap intervals.

## All questions

| Run | N | Original keys | Corrected keys | Difference (points) |
|---|---|---|---|---|
| bird_full | 148 | 54.1% (80) [45.9%, 62.2%] | 54.1% (80) [45.9%, 62.2%] | +0.0 [-6.1, +6.1] |
| bird_rules | 148 | 58.8% (87) [51.4%, 66.2%] | 54.1% (80) [45.9%, 61.5%] | -4.7 [-10.8, +1.4] |
| bird_graph | 148 | 66.9% (99) [58.8%, 75.0%] | 63.5% (94) [56.1%, 71.6%] | -3.4 [-9.5, +2.7] |
| bird_accuracy | 148 | 63.5% (94) [56.1%, 71.6%] | 62.2% (92) [54.1%, 69.6%] | -1.4 [-8.1, +5.4] |

## Only questions whose question and hint were not reworded

| Run | N | Original keys | Corrected keys | Difference (points) |
|---|---|---|---|---|
| bird_full | 108 | 67.6% (73) [58.3%, 75.9%] | 69.4% (75) [60.2%, 78.7%] | +1.9 [-3.7, +7.4] |
| bird_rules | 108 | 72.2% (78) [63.9%, 80.6%] | 68.5% (74) [59.3%, 76.9%] | -3.7 [-10.2, +2.8] |
| bird_graph | 108 | 78.7% (85) [70.4%, 86.1%] | 79.6% (86) [72.2%, 87.0%] | +0.9 [-6.5, +7.4] |
| bird_accuracy | 108 | 74.1% (80) [65.7%, 82.4%] | 77.8% (84) [70.4%, 85.2%] | +3.7 [-3.7, +12.0] |

## What changed

| Run | Keys corrected | Wrong became right | Right became wrong | Corrected keys that do not run |
|---|---|---|---|---|
| bird_full | 55 | 10 | 10 | 0 |
| bird_rules | 55 | 6 | 13 | 0 |
| bird_graph | 55 | 9 | 14 | 0 |
| bird_accuracy | 55 | 12 | 14 | 0 |

## Between runs, all questions

| Comparison | Original keys (points) | Corrected keys (points) |
|---|---|---|
| bird_rules minus bird_full | +4.7 [-1.4, +12.2] | +0.0 [-6.1, +7.4] |
| bird_graph minus bird_full | +12.8 [+5.4, +20.9] | +9.5 [+2.0, +17.6] |
| bird_accuracy minus bird_full | +9.5 [+1.4, +17.6] | +8.1 [+0.7, +16.2] |
| bird_graph minus bird_rules | +8.1 [+2.0, +14.9] | +9.5 [+3.4, +15.5] |
| bird_accuracy minus bird_rules | +4.7 [-1.4, +11.5] | +8.1 [+2.0, +14.9] |
| bird_accuracy minus bird_graph | -3.4 [-8.8, +2.0] | -1.4 [-6.8, +4.1] |
