# Comparing teachers for the next Swipe-Line policy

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
