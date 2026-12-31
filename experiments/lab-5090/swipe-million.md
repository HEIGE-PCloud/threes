# Swipe-Line capacity on frozen late-game replay

The 1,003,963-parameter model won 280 of 2,048 deals with 256 simulations per move. The 268,251-parameter control won 71 of the same deals. The paired win-rate difference was +10.21 percentage points (approximate 95% interval +8.54 to +11.87 points).

## Zero-search gameplay

| Adam updates | Epoch equivalents | 268K mean | 1M mean | 268K died before 400 | 1M died before 400 |
|---:|---:|---:|---:|---:|---:|
| 48,000 | 1.12 | 39,997 | 120,116 | 52.20% | 28.22% |
| 96,000 | 2.23 | 49,399 | 136,162 | 46.04% | 28.47% |
| 192,000 | 4.46 | 55,809 | 157,356 | 42.68% | 24.51% |
| 384,000 | 8.92 | 72,396 | 173,494 | 35.79% | 23.44% |

Every update draws 2,048 positions with replacement. Epoch equivalents divide the number of draws by the 88,145,190 training positions. Both models started from scratch and used the same sequence of training positions and symmetries.

## Final checkpoints with 256 simulations

| Metric | 268K | 1M |
|---|---:|---:|
| Mean | 388,391 | 620,087 |
| Died before move 400 | 5.13% | 2.39% |
| Reached 1,536 | 86.57% | 93.46% |
| Reached 6,144 | 38.33% | 61.38% |
| Reached 12,288 | 3.47% | 13.67% |
| Fitting time including initial compilation | 508 s | 1,338 s |
| Evaluation time including compilation | 382 s | 732 s |

The larger model improved both opening survival and high-tile play. Its held-out policy KL was 0.0744 compared with 0.1029 for the control. Relative gains in the discounted and final score losses were each below 1%. The 1M model at 48k updates already outscored the 268K control at 384k with zero search, using 215 versus 508 seconds of fit time.

The earlier online Gen 66 and Gen 163 policies averaged 231,757 and 199,954 respectively on this panel with zero search. They had much longer training and different replay histories. We did not compare the online models with search here. One training seed and a frozen dataset cannot establish whether increasing capacity would prevent the earlier oscillations. Intervals use the paired standard error across deals with a normal approximation.

[Runner and evaluation protocol](../../ops/SWIPE.md#offline-capacity-comparison) · [Measurements, checkpoint diagnostics and sampled learning curves](swipe-million.json)
