# Offline V4 policy correction experiment

Start from the paused Gen 31 EMA. Keep the actor and all online training files untouched. Use a separate checkout or source archive with the same JAX environment as V4.

```sh
python -Bu -m scripts.jax_zero.line_corrections /path/to/v4/run 31 data
python -Bu -m scripts.jax_zero.line_correction_trial /path/to/v4/run data results
```

The first stage reads verified replay from 14 completed generations. It reconstructs each card counter and absolute turn. Two independent 256-simulation searches with the current teacher play without exploration. Their average visit distribution replaces the historical policy target. The historical returns and auxiliary labels stay fixed.

* The training panel has 100,000 positions where both searches uniquely favor the same move over the teacher's raw choice.
* A second panel has 16,384 such corrections from separate held-out games.
* A third panel uses 16,384 unfiltered positions from other held-out games to reveal regressions.

The second stage starts all arms at the same policy and verifies its outputs. Each uses fresh Adam moments and a new EMA initialized with the teacher. The same seed supplies all batches and symmetries. The schedule uses 2,048 positions per update, BF16 and the original online rate multiplier of four with a fresh schedule. The four arms are interleaved by milestone. Every fit uses 12,000 updates, about 246 draws per example. This is an intentional overfit test.

| Arm | Change |
| --- | --- |
| Control | Normal V4 losses and pooling |
| Attention | Four learned queries weight parallel lines. Zero initial scores reproduce mean pooling. |
| Independent | Train the complete policy trunk with only policy cross-entropy. A disjoint value network cannot affect this update, so its fit is omitted. The resulting value predictions must not be used for search. |
| Recurrent | Repeat the last two blocks with tied weights and a learned residual gate per channel, initially zero. |

Read `results/live.json` for progress and `results/report.json` for checkpoint metrics. Both raw and EMA policies are scored. Compare held-out policy KL (lower is better), how often the model picks the suggested move, and the same quantities on positions with an initial probability deficit of at least 15 percentage points. Check ordinary positions and the same 2,048 zero-search validation deals for regressions. The fixed teacher must reproduce the original validation games. Reported fit time includes first-time compilation. Rerun the second command to resume from checksummed optimizer checkpoints.

The hard panels oversample disagreements by design. They measure imitation of consistent recommendations. Their agreement rates cannot establish whole-game performance or the optimality of those moves. This screen uses one seed and does not update the live model.

## Follow-up control for selection bias

The hard subset conditions on a search disagreement. For a comparison at the same dataset size, run the unmodified model on the first 100,000 shuffled training examples, retaining agreements too. Use the same frozen checkpoint, search configuration and held-out panels. Use separate output paths.

```sh
python -Bu -m scripts.jax_zero.line_corrections /path/to/v4/run 31 uniform-data --uniform
python -Bu -m scripts.jax_zero.line_correction_trial /path/to/v4/run uniform-data uniform-results
```

Compare both held-out arrays for equality before reporting paired changes. This extra arm was chosen after observing the first gameplay regression.

## Paired label experiment

The uniform control motivated a second comparison. Use exactly the same random boards and historical score targets. Change only the policy columns and train for 1,000 updates, the first gameplay checkpoint of the prior experiment. This script verifies the replay game IDs, turns, observations and auxiliary targets before fitting.

```sh
python -Bu -m scripts.jax_zero.line_label_trial /path/to/v4/run uniform-data uniform-results label-results
```

* Replay uses the original stored visit counts.
* Refreshed reruns each search with Gen 31 and the original search key and root noise.
* Clean uses the same key with root noise off.
* Pair reuses the uniform experiment with two independent noise-free searches per board. Its keys differ from the other arms.

Test all four students and the original Gen 31 on the usual 2,048 deals plus a separate 4,096-deal panel starting at 39173141, always with zero search. The two reference arms must exactly reproduce the earlier results. Training metrics in this comparison measure imitation of the same noise-free pair targets across arms, even when those were not the training labels.
