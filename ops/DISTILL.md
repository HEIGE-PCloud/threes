# Frozen Gen 12 policy study

The teacher is the original V8 Gen 12 EMA with 256 standard PUCT simulations,
no root noise and no move sampling. Its checkpoint digest is pinned in
[line_distill_data.py](../scripts/jax_zero/line_distill_data.py). Each
1,025,570-parameter student starts from the same EMA with fresh Adam state.
The shared trunk and policy head receive gradients from imitation alone.
Only greedy play is evaluated. The value head is not trained or calibrated
for use in subsequent search.

| Student | Training boards | Policy objective |
| --- | --- | --- |
| visits | Teacher games | Cross-entropy against visit fractions |
| sharp | Same as visits | Cross-entropy against squared, renormalized fractions (temperature 0.5) |
| hard | Same as visits | Cross-entropy against the teacher's preferred move |
| pairwise | Same as visits | Mean logistic loss ranking the teacher's move above each legal rival |
| student | Current greedy student games | Original teacher visit cross-entropy on the student's own boards |

Each round uses 2,048 new starting deals. All arms use the same deal IDs,
beginning at 834,100,000. Keep 1,048,576 positions uniformly sampled without
replacement from each set of complete trajectories. Refills and padded moves
are excluded. The fifth arm uses its EMA at the beginning of the round, with
the teacher labelling its positions using the actual card counters and turn
numbers. Every arm accumulates four rounds of data, keeping earlier positions.

Each round has 3,000 updates of 2,048 examples with identical row-index and
symmetry draws across arms. Use BF16 forward passes and persistent FP32 Adam
and EMA across rounds. Student five also needs extra teacher inference for
relabeling. Training budgets are matched by update count and panel size,
not elapsed time. Tied visit counts use the teacher prior for hard targets.
Ties are excluded from the move-agreement counts.

## Evaluation

Use 131,072 positions sampled once from the archived V8 256-search benchmark.
After each round, report KL, agreement, new matches and lost matches relative
to the original raw policy. Play 2,048 greedy games starting at 812,800,000
on the same deals as the existing search controls. These games stay outside
training. The primary comparison uses the final EMA and a further 8,192
deals starting at 851,600,000, shared with the unmodified zero-search model.
Use the final paired mean score difference against the starting model and
the visits student. Also inspect early exits, 6,144 reach and 12,288 wins.
Intervals describe sampling variation across deals for one training seed,
with no adjustment for multiple comparisons.

## Running on the 5090

The separate checkout is `/workspace/swipe-distill-g12`. Record its full Git
revision in `study.revision`. From there, run the CPU preflight before starting
[the Supervisor service](distill-g12.conf).

```sh
JAX_PLATFORMS=cpu ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_distill_queue --check
supervisorctl start threes-distill-g12
```

The queue waits without loading JAX until both search workers have exited and
all seven search results are complete. It verifies matched deal IDs and CSV
checksums before starting. The service enables `--full-tree` to run the
[full-tree PUCT comparison](BENCHMARK.md) after those seven results and before
the students. All five students still use the original V8 teacher and controls.
The eight-hour process timeout includes queue time.
The V8 trainer stays paused. No service is exposed on the network.

Read `results/live.json` for progress and `results/report.json` for completed
measurements. Each arm saves optimizer state after each round, per-game arrays,
and a final EMA export. Place a STOP file in the study's results directory
for a clean pause between jobs. To resume, move that file aside and start
the same service with unchanged code and inputs. Completed panels and
student checkpoints are validated and loaded on restart.
