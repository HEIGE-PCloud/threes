# Search randomness and simulation budgets in Threes

The frozen Swipe-Line V8 Gen 12 model searches using conventional PUCT
with no exploration noise or move sampling. We tested how often independent
searches disagree, how much randomness contributes to policy imitation
error, and what happens when we increase the search budget.

## Repeated search on the same boards

The [protocol](../../ops/NOISE.md) uses eight independent search streams
on each of 131,072 held-out positions. Each stream records the same tree
at 256, 512 and 1,024 simulations. Replaying the original keys reproduced
the original 256 visit counts exactly on all 2,048 positions checked.

| Simulations | Independent searches disagree | First 200 moves | Moves 201–1,200 | After move 1,200 | Mean distance between visit distributions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 2.804% | 0.258% | 2.053% | 5.199% | 1.601% |
| 512 | 2.833% | 0.287% | 2.143% | 5.117% | 1.621% |
| 1,024 | 2.866% | 0.288% | 2.203% | 5.114% | 1.624% |

The last column is total variation distance, the probability mass that
would have to move between actions to match the two distributions.
Averaging over all 28 pairs per board, quadrupling the budget changed
move disagreement by +0.062 percentage points (approximate paired 95%
interval +0.001 to +0.123). Late in the game the estimate was −0.086
points (−0.231 to +0.060). Neither effect suggests a large increase in
repeatability. The panel comes from 256-simulation trajectories and can
differ from the positions encountered when playing at other budgets.

### How often do the extra simulations change the decision?

| Continuing a tree | Move changed | New move in independent lower-budget search | New move in independent higher-budget search | Repeatable share of squared policy change |
| --- | ---: | ---: | ---: | ---: |
| 256 → 512 | 2.80% | 34.55% | 62.70% | 52.46% |
| 512 → 1,024 | 3.07% | 31.74% | 65.58% | 60.51% |
| 256 → 1,024 | 4.89% | 23.65% | 73.56% | 73.30% |

For each move change we check the new choice in the other seven streams.
Continuing from 256 to 1,024 changed 1.26% of opening moves and 7.87% of
late moves. On boards where a particular stream switched, other 1,024
searches chose the new move about three times as often as other 256 searches.
This is evidence for a systematic shift in what search prefers. Only full
games can show how that affects the score.

## How much imitation error comes from search randomness?

Compare the **same fitted 1M policy** from the [capacity experiment](../swipe-v8-g12-capacity/README.md)
with targets at all three budgets. Its training labels used 256 simulations.

| Simulations | Mean KL error | Random component of KL, two estimates | Share of KL, two estimates | Share of squared error |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 0.013983 | 0.001855 to 0.002478 | 13.27% to 17.72% | 14.37% |
| 512 | 0.019142 | 0.001833 to 0.002447 | 9.58% to 12.78% | 10.71% |
| 1,024 | 0.027101 | 0.001819 to 0.002436 | 6.71% to 8.99% | 7.84% |

The two KL estimates use the full eight-search average and the average
of the other seven searches. Their biases go in opposite directions in
expectation. The span between estimates is not a confidence interval.

At 256, the squared-error noise share was 14.37% (95% interval 13.72% to
15.03%). In the late game it was 14.73%. Random search draws therefore
explain a minority of the gap even where the largest errors occur. This
does not guarantee that a practical student could learn the remainder.
We have measured disagreement with search, not distance to optimal play.

At 1,024, the absolute estimated KL noise was similar. The noise fraction
fell primarily because the targets moved farther from the fitted student.
Independent 1,024-simulation searches also disagreed with the original V8
greedy move 9.02% of the time, up from 5.89% at 256.

[All noise metrics and clustered intervals](noise.json) ·
[Input and repeat hashes](manifest.json) ·
[Analysis code](../../scripts/jax_zero/line_noise_report.py)
