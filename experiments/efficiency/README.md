# Faster Transformer self-play on a shared RTX 4090

We froze the Gen 40 Transformer (268,126 parameters) and left the online
trainer running on the same GPU. The most promising configuration combines
the `exact` inference variant and `adaptive` search. **Search throughput rose
1.59×**. This result measures decisions per second. Whether a new model
reaches a given score sooner also depends on the training signal.

## Where the time goes

Gens 31–40 averaged 524.75 seconds per cycle, including 372.25 seconds in
self-play, 148.33 in training and 2.09 in validation. If the measured search
ratio carried over to the entire self-play phase with game length and the
rest of the cycle unchanged, a cycle would take about 386 seconds (1.36×
throughput). Longer or shorter games, gradient updates and different GPU
contention can change the result. No production speedup is claimed.

An [Nsight Systems kernel summary](nodes.csv) covers a warmed-up eight-simulation
search with CUDA graph nodes traced individually. The leading slice and add
fusions account for 17.4% and 14.1% of captured GPU kernel time. The latter
includes a large outlier on the shared GPU. These short trace percentages
do not establish the profile of a full 256-simulation search. We timed that
case separately without tracing.

## Inference and tree experiments

All [forward timings](forward.json) use 8,192 held-out positions from 21
Gen 40 games, twelve rounds of sixteen batches per variant with synchronization after each round of sixteen,
with the order reversed on alternate rounds. The table uses the median of
per-round baseline time divided by variant time. Greedy comparisons use
argmax of the returned policy on this panel.

| BF16 inference | Speed ratio | Changed greedy choices |
|---|---:|---:|
| Reference | 1.00× | 0 |
| Final query only | 1.18× | 63 |
| Plus first-layer lookup | 1.28× | 63 |
| Plus fused attention with FP32 dot output | 1.34× | 125 |
| Fused with BF16 rounding | 1.34× | 64 |
| All four blocks fused with BF16 rounding | 1.24× | 1 |
| Lookup and full final attention (`exact`) | **1.18×** | **0** |

The first attention projection of a board token depends only on its square
and tile rank. The implementation computes these 256 possibilities once
per batch and gathers them. Only the context token reaches the output heads,
so the final projection and feed-forward layers can discard the other tokens.
Keeping the last attention multiplication at its original shape avoided a
rounding difference that showed up on CUDA. The `exact` name records the
goal of that variant. Its policy probabilities and values matched on the
tested panel. Other batch shapes, compilers and devices still need checks.

A [first search comparison](trees.json) found identical actions, visits and
backed-up totals on the panel with a compact tree and with a 65,536-entry
swipe lookup. The trainer switched phases during that comparison. Baseline
time ranged from 2.74 to 10.60 seconds per batch, so we discard those
timings for ranking. Neither tree rewrite is part of the recommended path.

## Allocating simulations

The [repeat search test](search.json) ran during one self-play phase. It used
four interleaved rounds of 8,192 positions each, following a compile and
warmup pass. All versions used the same inputs and keys without exploration.
The comparison includes the network, tree traversal, game simulation and
backup. It excludes advancing real games, replay I/O and learning.

| Implementation | Simulations per decision | Median batch time | Speed ratio | Changed moves vs reference |
|---|---:|---:|---:|---:|
| Reference | 256 | 2.665s | 1.00× | 0 |
| Exact inference | 256 | 2.581s | 1.03× | 0 |
| Random allocation | 112 avg | 1.957s | 1.36× | 292 |
| Adaptive allocation | 112 avg | 1.752s | 1.51× | 155 |
| Exact + adaptive | 112 avg | 1.678s | **1.59×** | 155 |

Inference alone saved little in this search test. The small 1.03× difference
is within the variability of the individual runs. Every decision starts
with 64 simulations in the mixed modes. The GPU gathers one quarter of
lanes, continues their existing trees for 192 more simulations, and scatters
results back. Adaptive selection takes positions with the smallest gap
between the two most visited moves. Each lane keeps its own search key.
The choice of which lanes continue depends on the other positions in the batch.

This adapts [KataGo's playout cap randomization](https://arxiv.org/abs/1902.10565)
to fixed GPU shapes. Our experiment retains all policy targets and the
existing self-play exploration rules, including on cheap moves. This differs
from KataGo's choice to retain only full-search training positions.

## How much do the decisions change?

We sampled 8,192 positions without replacement per held-out collection
from Gen 36 through Gen 40, 40,960 positions in total. The model was always
Gen 40. [Recorded counts](decisions.json) compare nested prefixes of the same
tree against its 256th simulation and against another 256-simulation search
with independent chance samples. The two mixed modes here select from the
recorded prefixes, excluding any rounding effects from lane compaction.
The preceding timing test exercised actual compaction.

| Budget | Changed vs same tree | Changed vs independent tree | Mean policy TV vs independent |
|---|---:|---:|---:|
| 32 | 5.65% | 6.01% | 4.24% |
| 64 | 4.79% | 5.38% | 3.07% |
| 128 | 3.39% | 4.49% | 2.28% |
| 256 | 0% | 3.66% | 1.78% |
| Random 112 avg | 3.60% | 4.98% | 2.76% |
| Adaptive 112 avg | **1.81%** | **4.26%** | **2.87%** |

Total variation (TV) is half the sum of absolute differences in the four
visit fractions. The near ties targeted by adaptive search make the chosen
action more stable, but the entire policy target can still differ. Even
two full searches disagree. These are agreement figures, not measures of
correct play. Positions from the same game are correlated.

The adaptive disagreement with the same tree was 0.07% in the first 200
moves but 5.51% on the 5,804 boards containing a 6,144. This motivated a
separate `endgame` option. It prioritizes 6,144 boards with multiple visited
moves, using the visit margin within each group. If eligible games exceed
the lane budget, the cap still holds.

We checked that rule on a [separate panel](endgame.json) using the same
Gen 40 network and 16,384 held-out positions from Gen 41 and Gen 42.

| Selection at 112 simulations on average | All changes vs same tree | Changes on 6,144+ | All changes vs independent tree | Policy TV vs independent |
|---|---:|---:|---:|---:|
| Adaptive | 282 | 118 / 1,777 | 3.82% | 2.67% |
| Endgame | 284 | 0 / 1,777 | 3.96% | 2.49% |

Protecting late games moved almost the same number of changes to earlier
positions. Zero changes here follows from retaining full search for these
decisions at this occupancy. This panel checks the allocation rule on nested
visits. It does not certify exact agreement after GPU compaction or a change
in the probability of winning. Endgame selection has no separate timing or
learning result yet.

## Does the faster search teach a stronger network?

The [paired pilot](trial.json) is inconclusive. It resumed the same Gen 40
weights, optimizer and EMA independently for each arm. Each arm had a
45-second budget for synchronized search and updates, interleaved on the
shared GPU. A full search batch or block of 128 updates could finish just
past the cutoff. Compilation, setup and evaluation were excluded.

| Arm | Search seconds | Refreshed positions | Training seconds | Updates | Mean score | 3,072+ games |
|---|---:|---:|---:|---:|---:|---:|
| Initial | – | – | – | – | 66,336 | 425 |
| Full 256 | 24.55 | 73,728 | 20.68 | 5,120 | 67,549 | 437 |
| Exact + adaptive | 23.54 | 114,688 | 21.58 | 5,376 | 66,367 | 406 |

The adaptive arm refreshed 56% more targets. Both EMA models played the
same 4,096 fresh deals without search. Adaptive minus baseline was **−1,182**
points with an approximate 95% paired interval of **−3,742 to +1,378**.
This interval uses the standard error of per-deal differences for these two
models only. It excludes variation across runs. Neither superiority nor
equivalent playing strength is established.

This is a short offline test on one generation's 2,663,692 training rows.
Both arms re-searched a common shuffled prefix with exploration enabled,
replacing visit fractions on 2.8% and 4.3% of rows respectively. They kept
the same realized score, survival and rank labels. The rest of the old policy
labels stayed in the replay. Held-out policy losses were 1.059258 and
1.059271. Overall held-out loss rose from 2.9964 to about 3.014 in both arms.
This experiment cannot measure how cheaper moves change future states or
the frequency of wins in online training.

Keep V1 unchanged. For an adoption decision, compare separate online
branches from identical weights, Adam, replay and game streams over several
replay refreshes. Compare greedy validation on fresh matched deals and
frozen 256-simulation win rates at equal hardware time. Check the late-game
results separately. No experimental weights entered the live run.

## Running the experiments

Use the V1 training environment with JAX 0.6.2, zstd and a snapshot containing
the model, Adam state, episodes and replay. Set `RUN` to the read-only V1
run folder. The original study used an isolated working directory,
`XLA_PYTHON_CLIENT_MEM_FRACTION=.14` and a private compilation cache on a
shared RTX 4090. Check free VRAM before using another configuration.
The raw JSON includes seeds, batch sizes and individual search timings.
Choose fresh output filenames on each run.

```sh
GEN="$RUN/gen-0040"
python -m scripts.jax_zero.efficiency "$GEN" forward.json \
  --variants global lookup fused exact fused_bf16 all_fused --rounds 12 --calls 16
python -m scripts.jax_zero.efficiency "$GEN" trees.json --mode search \
  --variants baseline/compact baseline/line_lut baseline/adaptive baseline/random
python -m scripts.jax_zero.efficiency "$GEN" search.json --mode search \
  --variants exact exact/adaptive baseline/adaptive baseline/random
python -m scripts.jax_zero.efficiency "$GEN" decisions.json --mode decisions --rounds 5
python -m scripts.jax_zero.efficiency "$GEN" endgame.json --mode decisions \
  --panel-end 42 --seed 90421 --rounds 2
python -m scripts.jax_zero.efficiency_trial "$GEN" trial.json \
  --variants baseline exact/adaptive --seconds 45 --games 4096

nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o nodes \
  python -m scripts.jax_zero.efficiency "$GEN" unused.json --trace --mode search --sims 8
nsys stats -r cuda_gpu_kern_sum --format csv nodes.nsys-rep | sed -n '/^Time (%)/,$p' > nodes.csv
```

The earlier decision JSON predates the endgame selector. Re-running it with
the latest code adds a column. Comparisons involving wall-clock budgets will
also vary with GPU contention. For a fresh experimental training directory,
append `--inference exact --tree adaptive` to the V1 Python command. Use
`--tree endgame` to test the later allocation rule. With neither flag the
trainer follows the original 256-simulation path. The trainer records the
choice for resume. The optimizer, EMA, evaluation and replay
format stay unchanged. Do not point a new experiment at a running directory.

```sh
python -m unittest scripts.jax_zero.test_efficiency scripts.jax_zero.test_v1 \
  scripts.jax_zero.test_v1_efficiency scripts.jax_zero.test_rollout \
  scripts.jax_zero.test_budget_search scripts.jax_zero.test_fast_tree \
  scripts.jax_zero.test_fast_inference scripts.jax_zero.test_search
```
