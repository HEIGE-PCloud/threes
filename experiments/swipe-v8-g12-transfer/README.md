# Comparing teachers for the next Swipe-Line policy

**Root-scaled PUCT was the best teacher for all four students.** With the
ordinary six-block policy, it raised mean score by 18.2% over conventional
PUCT labels. Deaths before move 200 fell from 3.26% to 0.38%. Keep the
base student as the reference for the [depth study](../../ops/DEPTH.md).

## Which teacher produced the strongest greedy policy?

We fit 36 policies from V8 Gen 12, using the same 4,194,304 training
positions and three matched seeds. Every checkpoint played the same
8,192 fresh deals without external search. The original network averaged
251,618. The primary comparison uses 6,000 updates.

| Teacher for the six-block policy | Mean at 3k | Mean at 6k | Early exits at 6k | 6,144+ at 6k | Wins at 6k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conventional PUCT | 285,328 | 285,578 | 3.26% | 24.99% | 1.00% |
| Root-scaled PUCT | 330,505 | 337,584 | 0.38% | 30.40% | 1.48% |
| Sequential halving | 320,100 | 320,045 | 0.56% | 28.55% | 1.11% |

Relative to conventional PUCT, the 6k score gains were **52,006**
(adjusted 95% interval 44,836 to 59,176) for scaling and **34,467**
(27,352 to 41,582) for halving. Scaling beat halving by 17,539
(unadjusted paired 95% interval 12,614 to 22,464). Halving won the
[earlier test of gameplay with search](../swipe-v8-g12/README.md). Its
students learned from finalist scores while PUCT students used visit
fractions. The comparison includes both the search and its target format.

## Did a new architecture improve transfer?

| Student | Conventional PUCT | Scaled PUCT | Halving | Gain over base with scaled PUCT, adjusted 95% interval | Training seconds per 1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six-block base | 285,578 | 337,584 | 320,045 | Reference | 3.23 |
| Recurrent | 287,397 | 338,058 | 320,832 | +473 (−6,709 to +7,655) | 6.81 |
| Action-conditioned | 285,590 | 334,224 | 319,199 | −3,360 (−10,485 to +3,764) | 10.40 |
| Differentiable latent tree | 287,257 | 336,333 | 325,897 | −1,252 (−8,382 to +5,879) | 3.84 |

All nine adjusted architecture intervals included zero at 6k. With
halving, the latent tree showed a promising gain at the exploratory 3k
checkpoint (+7,506, adjusted interval +649 to +14,363). At 6k the
estimate was +5,852 (−1,154 to +12,858). Training times are medians over
1,000-update blocks after excluding the first block of each fit.

We averaged seed differences within deal before computing the intervals.
The [checker](check.py) verified the 73 game panels and 72 model files.
It adjusts for 11 comparisons at each checkpoint separately. The
[aggregate report](report.json) stores individual results, training curves
and unadjusted intervals. These estimates condition on the three seeds.
The [experiment](../../ops/TRANSFER.md) tests short policy-only training
on a fixed set of conventional PUCT positions. Online improvement with a
jointly trained value head remains untested.

## How often does search overrule the starting policy?

With the same 256 simulations per position, sequential halving chooses
a different move from the original V8 Gen 12 network about 2.5 times as
often as conventional PUCT. Root scaling accounts for much of this increase.
These are decisions on common boards. The gameplay comparison of the fitted
students is a separate part of the [experiment](../../ops/TRANSFER.md).

| Teacher | Moves changed from V8 | Change rate | Mean probability on top move |
| --- | ---: | ---: | ---: |
| Conventional PUCT | 7,684 | 5.86% | 62.61% |
| Root-scaled PUCT | 17,554 | 13.39% | 63.71% |
| Sequential halving | 19,476 | 14.86% | 72.55% |

The fixed sample contains 131,072 positions drawn from 2,048 conventional
PUCT games, with 2,046 distinct game IDs represented. Each teacher receives
the same public state and search keys. Resolve ties in PUCT visits with the
network prior. The halving targets are the softmax of finalist scores.

## Does increasing conventional search produce the same decisions?

Conventional PUCT and halving disagree on 13,963 positions (10.65%).
Use the eight independent searches per position from the [budget
study](../swipe-v8-search-noise/README.md) to check those positions.
Each row reports the fraction of those searches choosing each side's
original move, with any remaining mass on other legal moves.

| Independent conventional search | Matches conventional 256 | Matches halving 256 |
| --- | ---: | ---: |
| 256 simulations | 87.01% | 11.93% |
| 512 simulations | 80.58% | 18.04% |
| 1,024 simulations | 72.51% | 25.44% |

More simulations move some conventional searches toward the halving choice,
but most of the disagreement persists. This measures agreement with a
particular search algorithm. A high agreement rate does not establish that
one move leads to a higher expected score. The [frozen gameplay comparison](../swipe-v8-g12/README.md)
measures the strength of the teachers directly.

The [aggregate output](teachers.json) includes approximate 95% intervals
clustered by deal. Run `python -m scripts.jax_zero.line_teacher_report` from
the student workspace with the archived noise, distillation and teacher
directories alongside it. The report uses only NumPy and verifies the
checksums and alignment of the repeated searches.
