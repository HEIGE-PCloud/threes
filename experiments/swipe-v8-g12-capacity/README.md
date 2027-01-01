# How much policy capacity does Swipe-Line need?

**Keep the 1M control for now.** Larger policies fitted the available
positions more closely, but failed to deliver a clear improvement in greedy
play. The best initial architecture variant gained just 0.52% on independent
deals, with a 95% interval spanning zero. This is a short, warm-started
policy comparison on one dataset. It leaves the effects of additional data,
value training, wider cell representations and longer online runs open.

## Design

All eight students started from the V8 Gen 12 policy. The online trainer
stayed paused. We used the four archived panels from the [distillation
experiment](../swipe-v8-g12/README.md), with 4,194,304 positions and unchanged
256-simulation PUCT visit fractions. Each model received the same 6,000
Adam updates of 2,048 samples, then played 8,192 new games greedily.
Every model shared the same deal IDs and real draw streams. The primary
outcome was mean score. All win counts refer to making a 12,288 tile.

The [protocol](../../ops/CAPACITY.md) gives parameter counts, random seeds,
and training details. Wider models expand the line, cell and policy MLPs.
The six passes and the shared 48-channel cell representation are fixed.
All students replace the value branch with an inactive scalar output.
The small designs reallocate that budget to policy features. The resulting
weights are for zero-search play only.

## What another 6,000 updates bought

The unchanged V8 policy averaged 250,745. Training the same policy
architecture on the search labels raised that to 285,509, a gain of
13.9% or 34,764 points (paired 95% interval 26,475 to 43,054).
Early exits fell from 5.92% to 3.65% and reaching 6,144 rose from
21.30% to 25.09%. Wins went from 84 to 80, an inconclusive change.
The correct control for adding capacity is the fitted 1M policy.

## Is the policy underfitting?

Each entry below is mean KL divergence from the teacher's visit fractions
to the fitted policy. Lower means closer imitation. The training probe
uses the first 64 minibatches. The held-out probe uses 131,072 positions
from separate games. Both use the same EMA at each step.

| Model | Training at 6k | Held at 1k | Held at 3k | Held at 6k | Seconds per 1k updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M control | 0.011929 | 0.014210 | 0.014013 | 0.014082 | 3.35 |
| 2M | 0.011645 | 0.014228 | 0.014019 | 0.014106 | 5.04 |
| 4M | 0.011264 | 0.014290 | 0.014049 | 0.014150 | 9.64 |
| 8M | 0.010789 | 0.014442 | 0.014137 | 0.014262 | 18.33 |
| 1M larger head | 0.011928 | 0.014208 | 0.014012 | 0.014078 | 3.40 |
| 1M cell attention | 0.011927 | 0.014213 | 0.014020 | 0.014084 | 3.78 |
| 1M attention and head | 0.011918 | 0.014211 | 0.014010 | 0.014078 | 3.58 |
| 1M ordered lines | 0.011930 | 0.014211 | 0.014012 | 0.014088 | 3.46 |

Going from 1M to 8M reduced training error by 9.6% and raised held-out
error by 1.3%. The lowest observed held-out error for every student was
at 3,000 updates. From 3,000 to 6,000 all eight training errors fell and all
eight held-out errors rose. This pattern is consistent with overfitting to
the fixed labels. We evaluated gameplay only at 6,000 updates, so these
measurements cannot tell us which update count maximizes score.

Timings use the average over updates 2,001–6,000 on the RTX 5090,
including the two later probes. They exclude initial compilation and games.

## First comparison on 8,192 matched games

| Student | Mean | Median | Early exits | 6,144+ | Wins | Mean change vs control | Simultaneous 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M control | 285,509 | 240,736.5 | 3.65% | 25.09% | 80 | — | — |
| 2M | 285,392 | 241,510.5 | 3.58% | 25.12% | 92 | −117 | −11,515 to +11,280 |
| 4M | 289,272 | 242,557.5 | 3.41% | 25.94% | 83 | +3,762 | −7,555 to +15,079 |
| 8M | 288,562 | 241,689 | 3.50% | 25.57% | 104 | +3,052 | −8,645 to +14,749 |
| 1M larger head | 284,065 | 240,072 | 3.59% | 25.02% | 83 | −1,444 | −12,437 to +9,548 |
| 1M cell attention | 285,590 | 241,035 | 3.34% | 25.39% | 85 | +81 | −11,076 to +11,237 |
| 1M attention and head | 285,199 | 240,300 | 3.85% | 24.88% | 105 | −311 | −11,662 to +11,040 |
| 1M ordered lines | 293,138 | 244,834.5 | 3.31% | 25.77% | 109 | +7,629 | −3,585 to +18,843 |

All eight initialized models picked the same action as V8 on every held-out
position. All seven intervals include zero after a Bonferroni adjustment for
comparisons against the fitted control. We used paired differences and a
normal approximation. All intervals describe variation across deals for the
specific trained weights. Repeating the training seed could change the ranking.

The ordered-line model scores the four parallel lines of a swipe jointly
before pooling them, processing both line orders to preserve reflection
symmetry. It had the largest observed mean gain and the most wins.
We selected it for a second test with exactly the same model weights and
a new set of deals. Its apparent edge on the first panel is subject to
selection bias.

## Does extra capacity help at any stage?

The held-out [stage analysis](held-by-stage.json) uses the same teacher
positions across models. The 8M student had higher imitation error in all
three stages. Its error was 9.3% higher in the opening, 2.5% higher in the
middle and 0.8% higher late. The intervals below cluster observations by
deal and adjust for seven comparisons within each stage.

| Teacher move | Positions | 1M KL | 8M KL | 8M minus 1M, 95% interval | Share of total 1M KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–200 | 16,400 | 0.001378 | 0.001507 | +0.000073 to +0.000184 | 1.2% |
| 201–1,200 | 74,009 | 0.005040 | 0.005167 | +0.000079 to +0.000176 | 20.2% |
| 1,201 onward | 40,663 | 0.035661 | 0.035961 | +0.000066 to +0.000534 | 78.6% |

Positions after move 1,200 contribute 78.6% of the total divergence
from the search policy while representing 31.0% of sampled positions.
The average is therefore quite insensitive to opening behavior. The
estimate concerns imitation on teacher trajectories. It cannot distinguish
predictable errors from variability in the finite search or tell us the
score cost of an error.

The [ablation](../../scripts/jax_zero/line_capacity_probe.py) keeps the
co-trained base weights and turns off only the additions. This changed
the greedy move on 1.34%, 2.06% and 2.79% of boards for 2M, 4M and 8M
respectively. Turning off cell attention changed 0.51%, the larger head
0.30%, the hybrid 0.50% and ordered lines 0.11% (147 of 131,072).
The expanded networks used their extra units even where they failed to
beat an independently fitted smaller policy.

## Independent test on 32,768 new deals

| Model | Mean | Median | Early exits | 6,144+ | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M control | 285,121 | 241,755 | 3.77% | 25.21% | 327 |
| 1M ordered lines | 286,599 | 242,215.5 | 3.65% | 25.24% | 344 |

The observed gain fell from 2.67% to **0.52%**. The independent estimate
was +1,478 points per game (paired 95% interval −2,582 to +5,538).
The win-rate difference was +0.052 percentage points (−0.101 to +0.205).
Neither outcome establishes a clear advantage. The upper end of the score
interval corresponds to about 1.94% for these weights.

## Reproduction and data

* [Protocol and model definitions](../../ops/CAPACITY.md)
* [Training and evaluation code](../../scripts/jax_zero/line_capacity_trial.py)
* [First panel, settings and learning curves](report.json)
* [Stage and ablation results](held-by-stage.json)
* [Independent panel and model hashes](confirmation.json)
* [Verification script](check.py)

The JSON interval arrays contain the estimate and the lower and upper bounds.
The first-panel JSON uses individual intervals. The main table above adjusts
for all seven challengers. The second test concerns a single comparison
and its results are kept separate. Model files, optimizer states and
per-game arrays are excluded from the repository.
