# Search-based policy iteration

For the newer residual network and batched stochastic tree search, see [ZERO.md](ZERO.md).

The primary metric is the probability of reaching **12,288** from a normal deal. No benchmark below recorded a win. The checkpoint selector prioritizes wins on a fixed validation batch, breaking ties by mean score. The current risk target still discounts distant outcomes.

The Rust search plays complete normal-start games. Each round freezes the teacher, labels legal swipes with its chosen move, learns from the resulting trajectory, and uses the new checkpoint in the next search. This adapts AlphaZero's policy improvement loop to a game with explicit chance probabilities. Expectimax replaces MCTS. The teacher supplies a one-hot action target instead of visit counts. There is no PPO stage.

## Try the trained players

Run these commands in the repository's Nix development shell. Only GPU training needs Python.

```sh
nix develop
cargo build --release --locked --bins --example compare
target/release/evaluate --games 256 --seed 3000000 learned models/wide-005.bin --depth 2 --count-cards
target/release/examples/compare models/wide-005.bin --depth 1 --risk-weight 0 --games 2048 --seed 3000000
target/release/examples/compare models/wide-005.bin --depth 2 --games 1024 --seed 3000000
target/release/examples/compare models/wide-005.bin --depth 5 --time-ms 1 --games 256 --seed 2000000
```

The comparison alternates which agent plays first, pairs games by seed, and gives each game one worker. Both agents count cards. Depths of three and above enable caching. Time limits are soft, so timed results vary with machine load. The reported milliseconds per move include game simulation. The approximate 95% interval measures variation over paired game scores for a fixed checkpoint. It does not capture variation between training runs.

On macOS, `target/release/iphone --model models/wide-005.bin --manual` starts in manual mode. Space toggles automatic control. The live path uses counts only when it can reconstruct them from the opening. The results below are simulated games.

## What the network sees

The two heads share one ReLU layer. Every evaluation occurs **after** a possible spawn and **before** drawing the next hint. The visible hint determines the spawn candidates. The model never receives the actual hidden decks or random generator.

- **Layout models** take 16 tile ranks, five counter values, 50 board features and a constant. The policy logit starts with `Balanced / 100` and learns a correction. Layout features include neighboring pairs, gaps, lane occupancy and relationships between the highest ranks.
- **Raw models** use four bits per cell, five counter values, a constant and two padding zeros. They have no handcrafted score or layout features at inference. The initial teacher still uses the Balanced prior.
- The counter provides three ordinary counts, the bonus cycle position and possible remaining bonus slots. Unknown counts use zeros.

At width 32 there are 2,368 weights. Width 128 has 9,472 stored weights. The weights are grouped in blocks of 32 hidden units. Rust sums the contributions of all groups before applying the risk sigmoid.

For each legal swipe, average logits over all eligible positions and hinted cards. Fit a masked softmax to the teacher's choice. For the observed spawn, fit a sigmoid to discounted loss with binary cross-entropy. The last nonterminal board before a loss has target 1. Each preceding board multiplies that by 0.98. A win has zero loss throughout. This is a survival objective, not a direct estimate of final score or probability of making 6,144.

Search uses `max(-99, logit - risk_weight * predicted_loss)` at continuing leaves and -100 for a loss. Immediate wins retain priority. The original agent still prioritizes surviving the search horizon over its heuristic. Use `--untrained` in the comparison to isolate the effect of training under the new scoring convention. Depth 1 with risk weight 0 measures the distilled policy, including its exact one-swipe spawn averaging.

## Train and resume

Each command takes a fresh output directory. CPU training saves every generation and optionally copies the top validation checkpoint to `best.bin`. The next teacher is always the latest generation. Validation seeds must be disjoint from the current training run. Also keep them separate from training history when resuming.

```sh
target/release/train target/cpu --seed 6000 --rounds 6 --games 128 --epochs 3 --depth 2 --validation-games 192
target/release/train target/more --resume models/shape-004.bin --seed 6768 --games 128 --rounds 2
```

The Rust trainer resets Adam each generation. Pass the printed next seed and the same settings for an exact continuation on the same build. The selected CPU checkpoint was generation four. A pilot with fewer layout features and a deeper teacher gave no consistent validation gains.

On Apple Silicon, `uv` provides isolated MLX and NumPy dependencies. Rust generates a replay for one generation at a time and trains the next teacher through the Python driver. Each position stores features for the actual outcome and every candidate spawn. Replay files are temporary. The first 128-game replay occupied about 278 MiB.

```sh
uv run --python 3.12 scripts/train_mlx.py target/wide --width 128 --rounds 8 --epochs 4
uv run --python 3.12 scripts/train_mlx.py target/narrow --width 32 --rounds 8 --epochs 4
uv run --python 3.12 scripts/train_mlx.py target/raw --width 128 --raw --rounds 3 --epochs 8
uv run --python 3.12 scripts/train_mlx.py target/continued --resume models/wide-005.bin --seed 7024 --epochs 4
```

The MLX defaults use 128 games, depth 2 and seed 6000. Use `--teacher` to initialize only the search teacher, or `--resume` with matching width and representation to warm-start both teacher and student. MLX restarts minibatch shuffling from the provided seed. GPU runs can vary.

## Measurements on the M1 Pro

For the MLX layout runs, select by mean depth-1 validation score over 1,024 seeds starting at 500,000. Width 32 peaked at generation 1 and width 128 at generation 5. Both declined with further training. The raw model used its third generation. These runs differ in their trajectories and are not a controlled estimate of the independent effect of each feature.

| Agent | Depth | Games | Mean score | ≥1,536 | ≥3,072 | ≥6,144 | ms/move |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced | 1 | 2,048 | 17,892 | 82 | 0 | 0 | 0.0026 |
| raw-003 | 1 | 2,048 | 3,521 | 0 | 0 | 0 | 0.0057 |
| narrow-001 | 1 | 2,048 | 22,142 | 193 | 0 | 0 | 0.0069 |
| wide-005 | 1 | 2,048 | 23,437 | 226 | 2 | 0 | 0.0104 |
| Balanced | 2 | 1,024 | 72,010 | 648 | 105 | 0 | 0.0817 |
| wide-005 | 2 | 1,024 | 80,862 | 698 | 142 | 1 | 0.4370 |

Counts are cumulative. Games start at seed 3,000,000. Depth 1 disables the risk penalty. Depth 2 uses weight 8. The paired gain for wide-005 at depth 2 was 8,853 points with an approximate 95% interval of 3,920 to 13,785. One 6,144 is too little evidence to draw a conclusion about the endgame.

On the earlier CPU comparison starting at seed 1,000,000, shape-004 improved depth-1 mean score by 23.6% over 1,024 games. At depth 2 the paired mean gain was 3,942 with an interval of −1,106 to 8,990. At depth 3 over 256 games the mean scores were 152,038 learned versus 151,782 Balanced, with three versus nine games reaching 6,144.

The untrained control under the new scoring rules averaged 18,048 at depth 1 on the same 2,048 seeds as wide-005. Training alone added 5,389 points on average, with an approximate interval of 4,364 to 6,414.

### Equal time per move

Both players used the same soft 1 ms budget, iterative deepening up to depth 5, caching, and 256 seeds starting at 2,000,000. Each row is a separate paired run, so the time-dependent baseline varies.

| Checkpoint | Balanced mean | Learned mean | Completed depth, Balanced / learned | Paired mean difference and approximate 95% interval |
|---|---:|---:|---|---|
| shape-004 | 116,326 | 108,674 | 2.39 / 2.15 | −7,652 [−21,621, 6,316] |
| wide-005 | 111,068 | 94,546 | 2.39 / 2.02 | −16,523 [−27,908, −5,137] |

For this tight budget the original player remains preferable. The wide model improves fixed-depth play, but evaluating every leaf on the CPU costs enough to lose search depth. MLX accelerates training only. A useful next experiment is to batch evaluations across search leaves or distill the wide model into a cheaper evaluator, then repeat the timed comparison.
