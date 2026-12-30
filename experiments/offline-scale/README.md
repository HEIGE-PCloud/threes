# Model size and attention on frozen Threes replay

This is a short comparison of how efficiently four randomly initialized
networks learn the same self-play targets. The 4090 trainer stopped at
Gen 399 before the offline fits started. No offline weights were deployed.

| Model | Parameters | Design |
|---|---:|---|
| CNN 134K | 134,156 | Existing 36-channel model, three residual blocks, 14 features per cell, 200 hidden units |
| CNN 268K | 268,201 | 56 channels, three residual blocks, 19 features per cell, 240 hidden units |
| Hybrid 268K | 268,126 | 64-channel CNN stem, two attention blocks with width 96, four heads and 240 feed-forward units |
| Transformer 268K | 268,126 | Learned tile embeddings, four attention blocks with width 96, four heads and 136 feed-forward units |

The hybrid gives each cell a token and uses one extra token for the hint
and card counts. It uses learned cell embeddings and relative 2D attention
biases. The Transformer shares the token layout, attention heads and
position encodings. The two architectures allocate equal parameter budgets
differently, so this is a comparison of designs, not a single layer ablation.
All models see the legal action mask and use the existing losses.

## Protocol

- Gen 376–395 supplied 44,046,125 positions from 40,960 completed games.
  The Gen 396–399 holdout contains 8,761,229 positions from 8,192 games.
  Game IDs are disjoint. The generation labels refer to completion batches
  from continuous self-play with 256 simulations and a 0.995 discount.
- Seeds 401, 402 and 403 each use identical samples and board transforms
  across architectures. Each fit draws 2,048 positions per update with
  replacement from the entire training pool. All models use FP32 weights.
- Adam uses beta values of 0.9 and 0.999 and global gradient clipping at 1.
  Learning rate rises linearly to 0.0004 by update 2,000 and follows one
  cosine decay to 0.00008 by update 24,000. The boundary at 12,000 does
  not reset moments, bias correction, sampling, learning rate or averaging.
  EMA uses a new-weight fraction of max(1/t, 0.001) at step t.
- Every 1,000 updates we save mean minibatch loss and gradient norm over
  that block. Raw and EMA weights are measured separately on 131,072
  fixed training and 131,072 fixed held-out positions. Probes use NumPy
  seed 331. Checkpoints at 12k and 24k contain the EMA inference model
  and a separate full optimizer state.
- Gameplay uses midpoint and final EMA weights with exploration off. Each checkpoint plays
  512 fixed validation deals and 2,048 additional deals without search.
  Deal IDs begin at 30,000,000 and 473,000,000 respectively. The same
  2,560 deals are reused across fits for paired comparisons.
- The 256-simulation test uses positions from 76 selected Gen 128 early
  losses. The offline evaluator checks all 1,595 positions where a move
  could add at least 10 percentage points of four-swipe loss risk. The
  risk metric uses exact Rust enumeration. This probes tactical behavior
  on a selected subset and cannot establish full-game strength with search.
- Reported throughput is median batched forward passes in positions per
  second at batch 8,192 after warmup, measured on the first training seed.
  The Transformer was added as a separate job after the first three models.
  It used the same frozen inputs, settings and seeds. The timing benchmark
  excludes game logic and search. Equal updates cost different GPU time.

## Reproduction

Use the JAX 0.6.2 GPU environment described in [JAX.md](../../JAX.md).
Place the source settings, replay and episode files in a fresh data
directory following the paths in data.sha256. Also supply the original
tactical probe inputs positions.npz and risk.csv. The replay and model
files are stored outside Git.

```sh
sha256sum -c data.sha256
python -m scripts.jax_zero.scale_trial data runs --last 399
python -m scripts.jax_zero.scale_midpoint runs
python -m scripts.jax_zero.scale_report runs --plot comparison.png
python -m unittest scripts.jax_zero.test_scale_trial
```

To reproduce the staged experiment, pass `--models cnn-134k cnn-268k hybrid-268k`
for the first training command, then train with `--models transformer-268k`
in a second output directory. Run the midpoint evaluation on each directory
and pass the second directory with `--additional` to the report.

The report uses NumPy and optionally Matplotlib. The original training
seeds, episode panels and all model sizes are recorded alongside the logs.
