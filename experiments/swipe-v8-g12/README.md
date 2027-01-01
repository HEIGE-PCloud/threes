# Frozen Swipe-Line V8 Gen 12 experiments

These tests use the same 1,025,570-parameter EMA checkpoint. The three
questions are whether search improves at a fixed budget, how much of that
gain a policy can imitate, and whether the frozen features support a better
decision rule. The online trainer stayed paused.

**The small MLP was the strongest correction.** It raised the zero-search
mean by 9.3% on 8,192 fresh games. The best boosted trees gained 5.8%.
Training the full policy on its own boards with search labels gained 16.6%
with a larger data budget. Most of the benefit of search still required
running search at play time.

## Search

On [2,048 matched deals](../../ops/BENCHMARK.md#frozen-v7-and-v8-search-comparison), sequential halving had
the highest observed score and win rate. Its improvement over conventional
PUCT was 136,265 points per game (approximate paired 95% interval 107,160
to 165,370). Full-tree scaling gained 4,691 points over root scaling with
an interval spanning −22,851 to +32,234. There is little evidence here that
scaling deeper nodes helps.

| Method | Mean score | 6,144+ | 12,288 wins |
| --- | ---: | ---: | ---: |
| Greedy | 251,341 | 21.58% | 23 |
| Conventional PUCT | 616,033 | 58.35% | 300 |
| Root-scaled PUCT | 722,746 | 71.83% | 353 |
| Full-tree scaled PUCT | 727,437 | 72.61% | 351 |
| Sequential halving | 752,298 | 73.29% | 403 |
| Stratified halving | 749,538 | 74.07% | 396 |

Every search used 256 simulations per decision. All subsequent imitation
experiments use conventional PUCT for labels.

## Policy distillation

Each [student](../../ops/DISTILL.md) trained the trunk and policy on four
rounds of teacher labels, totaling 12,000 updates. The game results below
use greedy play on 8,192 deals outside the training and validation sets.
An early exit is a game ending before move 200.

| Method | Mean | Median | Early exits | 6,144+ | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting model | 250,371 | 206,212.5 | 5.65% | 21.29% | 73 |
| Teacher visit fractions | 284,118 | 240,228 | 3.58% | 24.74% | 84 |
| Sharpened fractions | 280,213 | 238,771 | 3.54% | 24.66% | 79 |
| Teacher choice | 270,851 | 215,412 | 4.36% | 22.85% | 82 |
| Pairwise ranking | 275,725 | 238,110 | 3.44% | 23.46% | 84 |
| Teacher visits on student boards | 292,025 | 243,870 | 3.48% | 26.05% | 96 |

Training on student boards yielded the highest mean, up 16.6% from the
starting model. The paired difference from training on teacher boards was
+7,907 points (−576 to +16,391). Sharpening changed the mean by −3,905
points (−12,170 to +4,360) relative to the same teacher visits. Neither
comparison established a clear advantage. The improvements in mean score
were clearer than the changes in win rate.

## Corrections to the frozen policy

Each [correction](../../ops/BOOST.md) adds a number to V8's score for each
legal swipe. The MLP and the first LightGBM model use the same 160 learned
features for that direction. Two additional tree models test raw tile ranks,
the hint and card counts, alone or together with the learned features. Even
the raw version starts from V8's move probabilities.

All four corrections learned from the same 1,048,576 positions. We chose the
stopping point by visit cross-entropy on 32,768 positions from separate games.
The full students above had four times as much training data. Their scores
provide context for the size of the gains. The direct comparison of boosting
and the MLP uses only the four corrections.

We verified that the two evaluators reproduced V8 game by game across
both sets of deals. Each exported forest also matched native LightGBM
predictions on the development set within floating-point tolerance.

### Zero-search play on 8,192 fresh deals

| Correction | Selected fit | Mean | Change | Median | Early exits | 6,144+ | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | — | 250,371 | — | 206,212.5 | 5.65% | 21.29% | 73 |
| MLP, learned features | 2,250 updates | 273,560 | +9.26% | 214,341 | 3.88% | 23.27% | 93 |
| Trees, learned features | 226 trees | 257,293 | +2.76% | 207,438 | 4.74% | 21.45% | 67 |
| Trees, raw features | 173 trees | 250,529 | +0.06% | 206,224.5 | 5.74% | 21.03% | 81 |
| Trees, both | 256 trees | 264,768 | +5.75% | 209,172 | 4.74% | 22.66% | 74 |

The 20,736-parameter MLP gained 23,188 points per game (15,003 to 31,374).
It beat the trees using the same learned features by 16,267 (8,179 to 24,355)
and the combined trees by 8,792 (578 to 17,006). The latter comparison is
close, especially given the number of variants tested. The combined model
reached the tree limit with its lowest development loss at the last step.
A larger forest remains untested.

The MLP reduced early exits by 1.77 percentage points (1.19 to 2.35)
and improved the rate of reaching 6,144 by 1.98 points (0.72 to 3.24).
Its win rate rose by 0.24 points (−0.06 to +0.55). A win-rate improvement
remains uncertain.

### Which errors changed?

On 131,072 held-out teacher positions, the MLP reduced the mean KL divergence
from search visit fractions to the predicted policy by 14.0%, from 0.01660 to
0.01428. But among the 130,434 positions with a unique most-visited move,
it corrected 926 disagreements and introduced 918. Top-choice agreement
remained 94.13% to two decimals. Counting each move equally missed a
meaningful change in gameplay. These data cannot identify which corrections
caused the score increase.

### How much of the search gain carried over?

We can compare directly with search on the separate **2,048 validation deals**.
The starting model averaged 251,341 without search and 616,033 with the
256-simulation teacher. Divide the improvement over the starting policy by
that 364,692-point difference.

| Method | Mean without search | Share of search gain | Approximate 95% interval |
| --- | ---: | ---: | ---: |
| MLP, learned features | 268,349 | 4.7% | 0.3% to 9.0% |
| Trees, learned features | 258,736 | 2.0% | −2.5% to 6.5% |
| Trees, raw features | 248,874 | −0.7% | −4.8% to 3.5% |
| Trees, both | 261,308 | 2.7% | −1.6% to 7.1% |
| Full student, teacher boards | 276,122 | 6.8% | 2.3% to 11.3% |
| Full student, student boards | 291,861 | 11.1% | 6.6% to 15.6% |

The frozen representation supports better decisions with a small extra
neural layer. All these methods leave most of the search gain on the table.
The study only tests greedy policy corrections. It leaves open how a
corrected policy or a new value head would perform inside search.

## Data and uncertainty

* [Settings](settings.json) record the two code revisions, seeds, software
  versions, and shared checkpoint digest.
* [Search comparisons](paired-search.json) include V7 controls as well as
  all V8 Gen 12 results.
* [Fresh games](fresh-summary.json) include the final matched differences.
  Early exits, tile rates and wins under `win` are percentages. Agreement is
  a fraction. The fitted size is MLP updates or tree count.
* [Validation games](validation-summary.json) include all four rounds of
  distillation as well as the final corrections.

Interval arrays list the estimate, lower bound, and upper bound. All intervals
are approximate 95% intervals for variation across paired deals, using one
training seed per method and no adjustment for multiple comparisons.
For differences we use 1.96 times the standard error of the per-deal
differences. For the share of search gain we use the paired delta method,
accounting for the common baseline and the variation in the denominator.
