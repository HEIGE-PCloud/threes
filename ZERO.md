# Stochastic tree search for 12,288

A win means merging two 6,144 tiles from a normal deal. Evaluation counts the **number of games** reaching each milestone. Practice games start with synthetic boards and have their own files and metrics.

## Run the player

The Rust binaries handle the simulator and tree. MLX handles training and batched inference on Apple Silicon. Use the repository's Nix shell for Rust, and uv for the Python dependencies pinned in the script. The new model uses its own format and batch interface. The older `iphone --model` path still takes the small binary evaluator described in [POLICY.md](POLICY.md).

```sh
nix develop
cargo build --release --locked --bin zero_expert --bin zero_search
uv run --python 3.12 scripts/zero.py evaluate models/zero.npz target/test.bin \
  --games 1024 --seed 8000000 --simulations 8
uv run --python 3.12 scripts/zero.py diagnose models/zero.npz target/test.bin
```

Use a new output file for each evaluation. Set `--simulations 0` for the policy including the one-swipe prior. `reached` gives cumulative counts at 1,536, 3,072, 6,144 and 12,288. In `diagnose`, outcome frequencies are sampled **per position**, so long games contribute more rows. Move agreement is against the replay's highest-weight action.

## Train

These are the settings used for the full-precision run. The three stages below refer to data generation, initialization and self-play. Run them from the repository root.

```sh
mkdir -p target/research
target/release/zero_expert target/research/expert.bin --games 8192 --seed 100000 --depth 2
uv run --python 3.12 scripts/zero.py bootstrap target/research/expert.bin target/research/start \
  --stages 1 --steps 3000
uv run --python 3.12 scripts/zero.py train target/research/start/bootstrap-01.npz \
  target/research/expert.bin target/research/run --seed 300000 --rounds 3 \
  --games 1024 --practice-games 512 --steps 3000 --simulations 8 \
  --validation-games 512 --validation-sims 8
```

To continue, repeat the last command with `--resume` and increase `--rounds` to the desired total. Use the same paths and settings. Keep the expert replay, original checkpoint and generation directories. The trainer restarts Adam at generation boundaries, retains completed generations and can reuse complete self-play files from an interrupted generation. Models and metrics are saved atomically. `best.txt` names the generation selected on fixed validation seeds by wins, then by successively smaller milestones. The latest generation supplies the next teacher. Reserve separate expert, training, validation and test seeds.

## What learns

- The 998,412-parameter network embeds 16 one-hot cell ranks, a one-hot visible hint and five scaled public counter features through a 384-unit projection. Three residual blocks and a final layer normalization feed four move logits and eight outcome logits. Only the public observation goes to the network.
- A separate one-swipe Balanced prior averages all eligible spawns, with a penalty for losing. The network adds a correction. Illegal moves are masked before softmax. Search samples positions, hinted cards and subsequent hints from public probabilities independently of the game RNG.
- PUCT balances predicted policy mass and observed mean value. Chance outcomes have separate children. Wins and losses back up 1 and 0. Other leaves use 55% predicted win probability, 25% mean probability of reaching 192 through 6,144, and 20% predicted survival beyond 50 more moves or victory. The auxiliary terms give the tree a signal before it has seen many wins. There is no sign flip or discount.
- The GPU scores one pending leaf per active game in a batch. Root visit fractions are the policy training targets. Training mixes in Dirichlet exploration at the root and occasionally samples the early moves. Evaluation disables both. Immediate winning swipes always take priority.
- Initial imitation uses an expert's moves. Later updates sample 40% expert, 46% normal self-play and 14% practice positions, rounding to 2,048 examples per step. The latest three generations contribute equally within each self-play source. Random rotations and reflections transform boards, move targets and priors together. Each position has seven undiscounted milestone labels from the final board, plus short-term survival.
- Practice starts with one 6,144 tile and a second 6,144 split into zero to five progressively smaller pieces. The pieces and several low cards are placed at random. These artificial boards supply positive labels. They do not represent the distribution of late positions reached by playing from a normal deal.
- Replay is a stream of 32 little-endian float32 values per decision. The fields are 16 cells, hint, five counter features, four prior scores, four action targets, final largest rank and moves remaining. Only the first 26 values cross the inference boundary.

## Numerical checks

The initial mixed-precision experiment overflowed on the first generation's update 1,353. Replaying that minibatch showed finite inputs, parameters and optimizer history. The third residual addition produced seven infinite entries before layer normalization. The same sum in FP32 peaked at 65,495.76. Training and inference now run in FP32. The optimizer clips the global gradient norm to 1 and checks the loss and gradient norm. Invalid weights cannot be saved.

The optional `bootstrap --normalize-prior` centers the prior over legal actions and divides by their standard deviation with a floor of 1. With identical seeds, 3,000 updates and no tree search, this variant reached 1,536 in 49 of 1,024 games versus 82 without scaling. The default keeps the original prior.

```sh
cargo test --locked
uv run --python 3.12 scripts/test_zero.py
```

## Results on Apple M1 Pro

The expert generated 5,899,119 decisions over 8,192 games. The first run used a mixed-precision initialization and six generations of 2,048 normal plus 1,024 practice starts each. The full-precision rerun used the commands above. Together they produced **15,360 normal self-play games and 7,680 synthetic endgames**. Across both runs and the prior comparison, 36,000 completed optimizer steps sampled 73,728,000 training examples including repeats. This count excludes the discarded nonfinite update attempt and small tests.

The selected checkpoint is generation 2 of the full-precision rerun. Generation 1, 2 and 3 reached 1,536 in 54, 58 and 51 of 512 validation games respectively. No validation player reached 3,072 in this run. The selected checkpoint itself saw 3,000 initialization steps and 6,000 self-play training steps. Its training history is separate from the earlier six generations.

Held-out normal starts, seeds 8,000,000 through 8,001,023. All entries count games reaching **at least** the stated tile.

| Method | 1,536 | 3,072 | 6,144 | 12,288 |
|---|---:|---:|---:|---:|
| Neural policy, 0 simulations | 80 | 0 | 0 | 0 |
| Neural PUCT, 8 simulations | 106 | 1 | 0 | 0 |
| Counted Balanced Expectimax, depth 2 | 648 | 131 | 2 | 0 |

The search budgets differ. The table compares outcomes for the stated configurations. The original depth-2 player remains stronger. In a separate set of 512 synthetic endgames starting at seed 9,000,000 with levels 0 through 5, eight simulations produced 196 final merges. None of these count toward normal wins.

A sample of 65,536 positions from the held-out policy-only games showed a calibration gap. The model predicted an average 35.1% chance of reaching 1,536, while 13.7% of those positions belonged to games that did. Predictions about 12,288 on normal boards have no observed successes to calibrate them against. The training set mixes a stronger expert, self-play and artificial endgames, so these estimates should be treated cautiously.

With the same first 256 test seeds, increasing the search budget from 8 to 32 simulations improved the 1,536 count from 21 to 46 and the 3,072 count from zero to three. Neither reached 6,144. Use `--games 256 --simulations 32` to repeat the deeper comparison.
