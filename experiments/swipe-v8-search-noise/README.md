# Search randomness and simulation budgets in Threes

**1,024 simulations won 529 of 2,048 games (25.83%).** On the same deals,
256 simulations won 300 (14.65%). The mean score gain was 30.43% at
3.88 times the elapsed cost. Independent searches still disagreed on about
2.8% of moves at all three budgets. More search changed which moves the
agent preferred, with little change in repeatability.

Jump to [full-game results](#complete-games-on-identical-deals) or
[the noise estimates](#how-much-imitation-error-comes-from-search-randomness).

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

## Complete games on identical deals

Each search started from the same deal IDs (812,800,000 through
812,802,047). The game stream is independent of simulated draws. Timing
includes compilation and completing the longest games on the RTX 5090.

| Standard PUCT | Mean | Median | Early exits | 6,144+ | Wins | Win rate | Minutes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 616,033 | 617,313 | 33 | 58.35% | 300 | 14.65% | 11.8 |
| 512 | 731,130 | 726,490.5 | 25 | 68.75% | 427 | 20.85% | 22.9 |
| 1,024 | 803,499 | 740,844 | 13 | 73.10% | 529 | 25.83% | 45.8 |

Moving from 256 to 512 gained 115,097 points per game (+18.68%, paired
95% interval +85,870 to +144,323 points). The win-rate gain was 6.20
percentage points (95% interval +3.91 to +8.49). Both budgets won 73 of
the same deals. There were 354 wins unique to 512 and 227 unique to 256.
A stronger average player can still lose games a weaker player wins.

Moving from 512 to 1,024 gained a further 72,369 points (+9.90%, paired
95% interval +40,510 to +104,228 points). The win-rate gain was 4.98
percentage points (+2.42 to +7.54). The overall increase from 256 to 1,024
was 11.18 percentage points (+8.78 to +13.59). These are unadjusted
intervals across deals for this checkpoint.

| Standard PUCT | Reached 1,536 | Reached 3,072 | Reached 6,144 | Wins among games reaching 6,144 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 1,869 | 1,699 | 1,195 | 25.10% |
| 512 | 1,929 | 1,805 | 1,408 | 30.33% |
| 1,024 | 1,953 | 1,843 | 1,497 | 35.34% |

More games reached 6,144 and a higher share of those went on to win. The
sets of games and board arrangements at 6,144 differ across players, so
these percentages cannot isolate the causal effect of searching more only
in the late game.

The [earlier 256-simulation sequential-halving player](../swipe-v8-g12/README.md)
averaged 752,298 with 403 wins in 11.6 minutes. The mean score difference
for conventional 512 relative to halving was −21,168 (−51,032 to +8,696).
The win-rate difference was +1.17 percentage points (−1.25 to +3.59).
Neither metric clearly separated these players on this panel.

Compared with 256-simulation halving, 1,024 conventional simulations reached
6,144 in four fewer games but won 126 more. The 1,024 player scored 51,201
points more per game (+21,560 to +80,842) and won 6.15 percentage points
more often (+3.64 to +8.66). The test leaves open whether training on those
more expensive labels would produce a better student per GPU-hour.

[Full game summaries and paired intervals](games.json) include both the
root-scaled and sequential-halving controls. All checksums and game IDs were
verified before computing the comparisons.
