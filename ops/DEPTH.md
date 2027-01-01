# How much depth helps at one million parameters?

This offline follow-up to the [teacher comparison](TRANSFER.md) tests how to
allocate roughly one million parameters between width and depth. Each model
has a hard upper limit of 1,004,994 parameters including all output tensors.
The smallest and largest differ by 0.67%. The separate earlier transfer
experiment keeps its original configurations.

## Architecture

One block reads four tiles in swipe order, once per row and column from
each end. It adds the combined messages back at each intersection, then
updates each cell with a second MLP. A path between arbitrary cells can
already exist after two blocks. More blocks supply additional nonlinear
processing with distinct weights. This differs from the recurrent student's
repeated use of the same pair of blocks. Neither operation advances the game.

| Blocks | Line hidden units | Cell hidden units | Total parameters |
| ---: | ---: | ---: | ---: |
| 6 | 352 | 192 | 1,004,994 |
| 9 | 232 | 136 | 1,004,034 |
| 12 | 176 | 88 | 998,274 |
| 18 | 112 | 80 | 1,001,154 |

Every model keeps the 48-channel cell stream, pooling and 64-unit policy
head. The scalar output is inactive and its 161 parameters count toward
the limit. Checkpoints are for greedy play only. An online policy/value
model would need to budget separately for an active value head.

## Comparison

1. Wait for all 36 transfer fits. Choose the teacher with the highest
   three-seed average zero-search mean on the ordinary six-block base
   student at 6,000 updates. Verify the underlying game IDs, counts and
   checksums. This selects an input to the study even if teacher differences
   are statistically inconclusive. No online setting changes automatically.
2. Use the selected teacher's 256-simulation targets for all four depths.
   The fixed dataset contains 4,194,304 training positions. Evaluate
   imitation separately on 131,072 held-out positions. Use the original
   sample order, including the public hint and card counters.
3. Train every depth from fresh weights. This avoids giving six blocks a
   pretraining advantage. Within each of the three seeds, copy the same
   initial non-block weights and use matched sample indices and symmetries.
   The objective is policy cross-entropy. Use BF16 matmuls, 2,048 samples per
   update, Adam, gradient clipping at 1, EMA 0.999 and the existing offline
   warmup and decay schedule peaking at 0.0004. All fits run for 24,000
   updates. This is a fresh training comparison within this study. Absolute
   scores need not match the warm-started transfer fits.
4. Measure zero-search gameplay after 12,000 and 24,000 updates on the same
   8,192 **new** deals starting at 946,500,000. The primary outcome is mean
   score at 24,000 updates. Record individual seed effects. Average within
   deal across seeds before estimating uncertainty across deals. The
   score_family_95 intervals use a Bonferroni correction for the three
   comparisons against six blocks, separately at each checkpoint. These
   intervals condition on the fitted weights. Three seeds provide a limited
   view of training variability.
5. Record loss, KL, early exits, 6,144 reach and 12,288 wins. Measure median
   inference time for 15 synchronized forward passes over 8,192 resident
   observations after warmup. This measures network latency and excludes
   search and simulation. For steady-state training speed use seconds per
   1,000 updates, excluding the first block for each fit to avoid compilation.

## Running and checking

Use a sibling directory /workspace/swipe-depth-g12 with scripts/jax_zero,
ops/depth-g12.conf and ops/depth-g12.sh from b583405. Store the full
revision in study.revision. Install the config under /etc/supervisor/conf.d
and start only threes-depth-g12 after a targeted Supervisor update. Its
shell wrapper waits for threes-transfer-g12 to exit before importing JAX.
The worker checks for a complete transfer report and a stopped V8 trainer.

Follow study.log and results/live.json. Read results/report.json for
completed games. Restart at the same revision to recover from the saved
12,000-update optimizer checkpoint or skip completed fits. To stop the
depth study, create results/STOP. Remove that marker only for an intended
restart.

Run the following in the depth workspace with the project environment to
verify the final reports against the archived scores and models.

```sh
../threes-lab/.venv/bin/python -B - <<'PY'
from scripts.jax_zero import line_depth as d
from scripts.jax_zero import v1, architecture_trial
report = v1.read(d.REPORT)
assert report["complete"] and len(report["results"]) == 24
assert report["settings"]["parent"] == v1.digest(d.PARENT / "report.json")
assert d.select(v1.read(d.PARENT / "report.json"), d.transfer.checked_labels())[0] == report["settings"]["teacher"]
for depth in d.WIDTHS:
    for seed in d.SEEDS:
        for step in d.CHECKS:
            tag = d.key(depth, seed, step)
            row = report["results"][tag]
            path = d.OUT / f"{tag}.npz"
            assert row["model"] == v1.digest(path)
            weights = architecture_trial.restore(path, d.initialize(depth, seed))
            assert d.count(weights) == row["parameters"] <= d.LIMIT
assert report["summary"] == d.summarize(report)
print(report["summary"]["24000"])
PY
```
