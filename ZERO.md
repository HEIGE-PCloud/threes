# Stochastic tree search for 12,288

A win means merging two 6,144 tiles from a normal deal. Evaluation counts the **number of games** reaching each milestone. Practice games start with synthetic boards and have their own files and metrics.

## Score-based GPU self-play

Run from the repository root on Apple Silicon with MLX and uv. The training command initializes a fresh network. It reads only its own normal-start trajectories. Expectimax runs separately on reserved benchmark seeds. Neither the Balanced heuristic nor a previous checkpoint supplies move preferences.

```sh
nix develop
cargo build --release --locked --bin zero_search --bin evaluate
uv run --python 3.12 scripts/selfplay.py target/score-long
```

The defaults give 128 generations, 2,048 new games per generation, 32 simulations per swipe and 12,000 optimizer updates per generation. This makes 262,144 self-play games and 1,536,000 updates with batches of 2,048 sampled decisions. MLX batches inference and backpropagation on the GPU. Rust handles the games, public card counter, chance sampling and tree search on the CPU.

- Training starts at seed 20,000,000. Each generation advances the seed by 2,048. Exploration adds 10% Dirichlet noise at the root and occasionally samples moves during the first 24 swipes. All eight rotations and reflections are sampled uniformly during fitting.
- Updates draw approximately equal shares from each of the most recent six generations, including the current one. The optimizer restarts at generation boundaries. The most recent model generates the next games.
- Validation uses the same 512 deals starting at seed 30,000,000 every generation with exploration off. Selection compares win counts first and breaks ties by mean final score. Reserve different seeds for the final evaluation.
- The run retains all replays and checkpoints. At 400 moves per game the full run uses about 18 GB. A replay uses an eight-byte `THRSP01\n` header and 34 little-endian float32 fields per decision. Compared with the older 32-field layout below, the prior columns contain just a legal mask (0 or −1000). The two appended fields hold final score and discounted future score gain. Only the first 26 fields go to the player.

### Search and training schedule

The long experiment started at 32 simulations per swipe and 1,200 updates per generation. From generation 25 onward self-play uses 256 simulations. From generation 28 onward fitting uses 12,000 updates. Validation stays at 32 simulations. Resume that run with

```sh
uv run --python 3.12 scripts/selfplay.py target/score-long --resume \
  --increase-at 25 256 --steps-at 28 12000 --pipeline
```

For a fresh reproduction of that history use a new directory, omit `--resume` and include `--steps 1200` to specify the original budget. On resume, the trainer reads the starting step count and any recorded update increase from `settings.json`. The search budget change must precede any affected self-play. A step increase can reuse a finished replay if fitting has yet to produce a checkpoint. Each new report records the actual number of updates and the cumulative count including earlier generations.

### Small convolutional model

`--architecture cnn` uses a 67,078-parameter residual CNN. Each cell is one-hot encoded across 16 channels, including empty. A 3×3 convolution produces 32 channels. The visible hint and five public counter features are projected to 32 values and added at every cell. Two residual blocks with two 3×3 convolutions each feed a pointwise projection and a position-sensitive dense readout. The policy mask, losses, FP32 training, search and augmentation are shared with the MLP. The first weight tensor's rank identifies the architecture when loading a checkpoint.

For a random start, omit `--distill-from`. To initialize from the last complete dense checkpoint of the long run, use a separate directory.

```sh
uv run --python 3.12 scripts/selfplay.py target/cnn-long --architecture cnn \
  --distill-from target/score-long/gen-0029 --seed 80000000 --steps 12000 \
  --increase-at 1 256 --pipeline
```

The one-time initialization uses randomly initialized student weights and a frozen teacher. It takes as many updates as one generation. Training uses earlier completed replays at the same search budget up to the replay window, here generations 25–28. For the move and discounted gain distributions, 75% of each target comes from the replay and 25% from the teacher on the same transformed observation. Final score, milestones and survival use the observed outcomes. The teacher saw generation 29 during its own training. The student never samples those games directly during initialization.

The saved `initial.npz` plays the first new games. Subsequent updates use only CNN self-play. The progress counters cover self-play generations and exclude initialization. Resume with the same command plus `--resume`.

```sh
uv run --python 3.12 scripts/survival.py target/score-long/gen-0029/validation.bin \
  target/score-long/gen-0029/model.npz target/cnn-long/initial.npz
```

This diagnostic isolates full boards with an ordinary hint and exactly one mergeable pair. There are two legal directions and a deterministic spawn for each. It keeps positions with one fatal swipe and one that allows play to continue. It scores each raw policy on the same boards, independently of the action taken in the replay. The diagnostic supplies no features to training or search.

### Comparing discounts

A new run can use `--discount 0.95` to change the multiplier in the gain target and every PUCT backup. The default is 0.98. The model stores this value for evaluation. Older checkpoints without a discount field use 0.98. The separate `--final-score` option selects the final-score head instead.

To test several discounts on an existing generation with the same positions, run

```sh
uv run --python 3.12 scripts/compare_discounts.py target/score-long target/discounts-28 \
  --generation 28 --discounts 0.90 0.95 0.97 0.98 0.99 0.995
```

Use a fresh output directory. The script checks the original gain targets before fitting. It computes consecutive board score differences, uses the saved terminal score for the last swipe, and accumulates gains backwards within each game. Each alternative starts with the same previous checkpoint and uses the original sampling seed, replay order, update schedule and validation deals. Only the gain labels and the discount during evaluation change. The script reuses the original validation as the baseline and pairs the scores by opening observation. The policy targets still come from the original self-play. This isolates a single refit and does not measure adaptation over multiple generations.

### Inference performance

The search reuses its node and packet buffers and caches board points. MLX compiles inference with frozen weights for each batch of games. Score-based self-play rounds batches above 256 up to multiples of 128. Validation retains the original power-of-two sizes because matrix shape can affect FP32 rounding. The `padded_leaves` metric counts all rows sent through the network, including unused rows.

On the M1 Pro, a single paired test with generation 24, 2,048 exploratory games from seed 54,000,000, and 32 simulations took 83.44 seconds before these changes and 62.54 seconds after. Two games diverged. Both trials reached 1,536 in 347 games and 3,072 in three. The 512-game generation 24 validation replay matched the original byte for byte. These timings measure the 32-simulation workload only.

### Asynchronous self-play

Rebuild `zero_search` and pass `--pipeline` on each invocation to overlap CPU tree search with MLX inference. This runtime option can change at a generation boundary. The trainer always uses synchronous validation. The standalone `scripts/zero.py evaluate` command also accepts `--pipeline` for timing experiments.

```sh
cargo build --release --locked --bin zero_search
uv run --python 3.12 scripts/selfplay.py target/score-long --resume --increase-at 25 256 --pipeline
```

Rust keeps up to `--batch` games active in Rayon jobs of at most 32 games. Each game waits for its own prediction before selecting another leaf. Terminal branches finish locally, and a free slot starts the next unused seed if any remain. A bounded queue sends ready jobs to one thread that owns the MLX pipes.

With at least 1,024 active games, Rust groups roughly half of them into each request. MLX submits the next batch before returning the previous result. This lets workers update one group of trees while the GPU evaluates another. Once fewer than 1,024 games remain, Rust drains the pending reply and combines remaining work into a single batch per round to limit launch overhead. The `deferred_batches` metric counts batches submitted asynchronously. Replay episodes can arrive in a different order, and changing GPU matrix shapes can affect FP32 rounding.

On the M1 Pro, the same generation 24 checkpoint and 2,048 exploratory deals starting at seed 54,000,000 gave the following single-run measurements.

| Workload | Synchronous | Pipeline |
|---|---:|---:|
| 32 simulations, all games to completion | 62.54 s | 54.14 s |
| 256 simulations, first 12.58 million leaf evaluations | 566,566 leaves/s | 903,247 leaves/s |

The 32-simulation replays matched byte for byte after pairing episodes by starting observation. The 256-simulation sample measures the opening with full batches. It excludes the smaller batches at the end of the generation, fitting and validation.

### Reward and search

The 1,017,662-parameter FP32 model uses a 384-unit projection and three residual blocks. It outputs four policy logits, seven tile milestone logits, a survival logit and two distributions over 25 score values. The inputs are the one-hot tile ranks and visible hint plus five scaled counter features. Illegal actions are masked separately.

For a transition from board score `S` to `S'`, including the spawned tile, the gain is `S' - S`. By default the target for each move is this gain plus 0.98 times the next move's target, with zero future gain after termination. The other distribution predicts the undiscounted final score. Each label splits its mass between adjacent bins on the support `0, 3, 6, 12, …, 25,165,824` in proportion to the distance in points. The loss adds policy cross-entropy, gain cross-entropy, half the final-score cross-entropy and a quarter of the mean binary cross-entropy over the eight auxiliary outcomes.

Search backs up the expected discounted gain in points, counting each simulated score change once. The final score, milestone, win and survival heads are auxiliary training signals. This objective can favor an early merge over a more valuable long-term plan. Keep measuring actual wins and high tiles. An immediately available win is always taken.

To compare the undiscounted objective, use a separate directory.

```sh
uv run --python 3.12 scripts/selfplay.py target/score-final --final-score --rounds 5
```

With `--final-score`, the same network learns both distributions but the search takes its leaf estimate from the **final score** distribution. A leaf with score S and expected final score F returns max(0, F − S). The tree adds every simulated score delta with no discount, including the last move of a losing game. Thus each action compares expected final points relative to the same parent score. A terminal state has no further gain. The flag is saved in the model so evaluation automatically uses the trained search mode. Keep the flag when resuming this run.

At the root, search tries every legal swipe before revisiting any, except for a known win. Score search accepts at least four simulations, or zero for the policy alone. The PUCT comparison maps the mean return `Q` to `Q / (Q + 128 + S / 12)` locally, then adds `0.14 × prior × sqrt(1 + parent visits) / (1 + move visits)`. Untried moves use the node's predicted gain. The policy trains on root visit fractions.

### Reward comparison on Apple M1 Pro

Both runs started from the same random weights with identical training seeds and 32 simulations per move. Each generation played 2,048 new normal games and trained for 1,200 updates. The table gives mean final board scores on 512 matched validation deals starting at seed 30,000,000. The columns differ in the value used for search during both self-play and evaluation. Both networks learned the same two score targets.

| Generation | Discounted gain | Expected final score |
|---:|---:|---:|
| 1 | 6,069 | 3,926 |
| 2 | 9,016 | 6,122 |
| 3 | 11,049 | 6,620 |
| 4 | 12,210 | 6,856 |
| 5 | 12,650 | 6,286 |

With the generation 5 discounted model frozen, switching just the search objective to expected final score yielded 7,625 on the same deals. Both comparisons favor discounted gains early in this run. They cover one initialization, and neither five-generation run reached 12,288. The longer experiment keeps the default discount.

### More updates and undiscounted search at generation 26

This experiment forks one generation from the saved generation 25 weights. Both arms play the same 2,048 exploratory deals starting at 20,051,200 with 256 simulations per move. The discounted arm reuses the completed generation 26 replay. The other arm regenerates it with expected final score in search. Five older replay files (generations 21–25) remain common. The two heads and loss weights are unchanged. Each fit starts from generation 25 with a fresh optimizer, identical sampling seed and the same learning rate schedule stretched over its own step budget.

```sh
uv run --python 3.12 scripts/compare_selfplay.py target/score-long target/score-comparison \
  --generation 26 --steps 1200 4800 12000 --policy-seed 73000000
```

Use a fresh output directory. The script saves checkpoints and validation replays for the new fits. It reuses the original discounted checkpoint and validation file for 1,200 steps. `results.json` reports differences from that baseline, paired by opening board, hint and counter. The 95% intervals resample matched deals 10,000 times. They measure variation across deals for a single training run. The optional policy test uses 4,096 separate deals and zero simulations.

| Search during self-play and validation | Updates | Validation mean | Median | ≥1,536 | ≥3,072 | Policy-only mean |
|---|---:|---:|---:|---:|---:|---:|
| Discounted gain | 1,200 | 30,412 | 26,628.0 | 109 | 3 | 1,662 |
| Discounted gain | 4,800 | 32,531 | 27,192.0 | 122 | 4 | 1,769 |
| Discounted gain | 12,000 | 33,988 | 27,471.0 | 138 | 2 | 1,912 |
| Final score | 1,200 | 9,336 | 3,586.5 | 15 | 1 | 1,652 |
| Final score | 4,800 | 9,922 | 4,491.0 | 16 | 0 | 1,715 |
| Final score | 12,000 | 10,380 | 4,357.5 | 16 | 2 | 1,861 |

The validation columns use 512 fixed deals at 32 simulations. No validation player reached 6,144. Switching only the search on the original generation 26 model dropped its mean from 30,412 to 11,470. With the same weights, 232 final-score games ended within 200 swipes versus 41 discounted games. During exploratory self-play with generation 25 weights, the two objectives averaged 59,863 and 98,849 respectively. They reached 3,072 in 49 and 452 games. This measures a one-generation switch from a discounted history. Both objectives use the same PUCT scaling, which compresses large returns more strongly.

Two additional checks compared the discounted 12,000-step and 1,200-step checkpoints at 32 simulations using `scripts/zero.py evaluate` with `--batch 2048`. On 512 deals from seed 74,000,000 the mean difference was +2,184 (paired 95% interval −1,016 to +5,381). On 2,048 deals from 75,000,000 it was +2,119 (+403 to +3,850). On that larger set the median improved by 330 points and the ≥3,072 count rose from 11 to 12. Higher means alone give little evidence about 12,288.

### Checkpoints and evaluation

`progress.json` records the latest completed generation, the best generation, and cumulative game and step counts. Each `gen-NNNN` folder contains `model.npz`, `self.bin`, `validation.bin` and `metrics.json`. For an interrupted run, repeat the training command with `--resume` after the previous process exits. It keeps completed generations, reuses complete self-play from an unfinished generation and repeats that generation's training. Increase `--rounds` to extend the run. Keep other settings unchanged.

To benchmark the validation-selected model, use a fresh output path for each evaluation. Run the same deals with `--simulations 0` to measure the network alone. In diagnostics, `policy_outvoted` is the fraction of sampled decisions where another swipe got strictly more visits than the network favorite.

```sh
run=target/score-long
best=$(python3 -c 'import json,sys; print("%04d" % json.load(open(sys.argv[1]))["best"])' "$run/progress.json")
model="$run/gen-$best/model.npz"
uv run --python 3.12 scripts/zero.py evaluate "$model" target/score-test.bin \
  --seed 40000000 --games 1024 --simulations 32
uv run --python 3.12 scripts/zero.py diagnose "$model" target/score-test.bin
target/release/evaluate --seed 40000000 --games 1024 expectimax --count-cards --depth 2
```

## Earlier mixed training experiment

The remaining sections describe the historical `models/zero.npz` checkpoint and how to reproduce it. The score-based run above is independent of this workflow.

### Run the player

The Rust binaries handle the simulator and tree. MLX handles training and batched inference on Apple Silicon. Use the repository's Nix shell for Rust, and uv for the Python dependencies pinned in the script. The new model uses its own format and batch interface. The older `iphone --model` path still takes the small binary evaluator described in [POLICY.md](POLICY.md).

```sh
nix develop
cargo build --release --locked --bin zero_expert --bin zero_search
uv run --python 3.12 scripts/zero.py evaluate models/zero.npz target/test.bin \
  --games 1024 --seed 8000000 --simulations 8
uv run --python 3.12 scripts/zero.py diagnose models/zero.npz target/test.bin
```

Use a new output file for each evaluation. Set `--simulations 0` for the policy including the one-swipe prior. `reached` gives cumulative counts at 1,536, 3,072, 6,144 and 12,288. In `diagnose`, outcome frequencies are sampled **per position**, so long games contribute more rows. Move agreement is against the replay's highest-weight action.

### Train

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

### What learns

- The 998,412-parameter network embeds 16 one-hot cell ranks, a one-hot visible hint and five scaled public counter features through a 384-unit projection. Three residual blocks and a final layer normalization feed four move logits and eight outcome logits. Only the public observation goes to the network.
- A separate one-swipe Balanced prior averages all eligible spawns, with a penalty for losing. The network adds a correction. Illegal moves are masked before softmax. Search samples positions, hinted cards and subsequent hints from public probabilities independently of the game RNG.
- PUCT balances predicted policy mass and observed mean value. Chance outcomes have separate children. Wins and losses back up 1 and 0. Other leaves use 55% predicted win probability, 25% mean probability of reaching 192 through 6,144, and 20% predicted survival beyond 50 more moves or victory. The auxiliary terms give the tree a signal before it has seen many wins. There is no sign flip or discount.
- The GPU scores one pending leaf per active game in a batch. Root visit fractions are the policy training targets. Training mixes in Dirichlet exploration at the root and occasionally samples the early moves. Evaluation disables both. Immediate winning swipes always take priority.
- Initial imitation uses an expert's moves. Later updates sample 40% expert, 46% normal self-play and 14% practice positions, rounding to 2,048 examples per step. The latest three generations contribute equally within each self-play source. Random rotations and reflections transform boards, move targets and priors together. Each position has seven undiscounted milestone labels from the final board, plus short-term survival.
- Practice starts with one 6,144 tile and a second 6,144 split into zero to five progressively smaller pieces. The pieces and several low cards are placed at random. These artificial boards supply positive labels. They do not represent the distribution of late positions reached by playing from a normal deal.
- Replay is a stream of 32 little-endian float32 values per decision. The fields are 16 cells, hint, five counter features, four prior scores, four action targets, final largest rank and moves remaining. Only the first 26 values cross the inference boundary.

### Numerical checks

The initial mixed-precision experiment overflowed on the first generation's update 1,353. Replaying that minibatch showed finite inputs, parameters and optimizer history. The third residual addition produced seven infinite entries before layer normalization. The same sum in FP32 peaked at 65,495.76. Training and inference now run in FP32. The optimizer clips the global gradient norm to 1 and checks the loss and gradient norm. Invalid weights cannot be saved.

The optional `bootstrap --normalize-prior` centers the prior over legal actions and divides by their standard deviation with a floor of 1. With identical seeds, 3,000 updates and no tree search, this variant reached 1,536 in 49 of 1,024 games versus 82 without scaling. The default keeps the original prior.

```sh
cargo test --locked
uv run --python 3.12 scripts/test_zero.py
```

### Results on Apple M1 Pro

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
