# Frozen Swipe-Line benchmark

## Single-game V9 inference

Use a separate GPU worker with the existing JAX CUDA environment and a C++17
compiler. This player uses one deal and one tree at a time. Only four files
are needed from the frozen run for a given generation. Copy `settings.json`
and the corresponding `gen-NNNN/{model.npz,metrics.json,hashes.json}` into
the same relative paths. The loader checks the model digest and selects
the pre- or post-G93 discounts from the configuration and checkpoint.
No optimizer state, replay, trainer or access to its stream is required.

### Calibrate first

Run from the checkout root. Here G103 is an example of a scheduled-discount
checkpoint. Keep the checkpoint, seed range and budget fixed for scored games.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -Bu -m scripts.jax_zero.solo_eval run 103 profile-fixed \
  --profile-batches 1 16 32 64 128 256 --simulations 1024
python -Bu -m scripts.jax_zero.solo_eval run 103 profile-time \
  --profile-batches 32 64 128 256 --seconds 1
```

The timing probe takes positions every 256 turns from a separate greedy
stream. It excludes forced choices and compilation. Each batch width receives
the same positions. `reference.json` measures the original JAX search with
one lane. Fixed-count mode uses the same simulation count for both players
and reports their median latency ratio. Timed mode includes a 256-visit
JAX reference for context only. Compare `profile.json` across widths for
distinct boards evaluated, completed simulations, depth, agreement with
the reference action, and latency. Measure playing strength on complete games.

The CPU tree caches public states and swipes. Each batch reserves in-flight
visits in the PUCT exploration term and leaves mean values unchanged. Repeated
samples of the same pending leaf share one neural call and each receive a
backup. The tree starts with small batches to limit repeats near the root.
It evaluates unique unresolved leaves with the frozen BF16 JAX network.
Immediate wins and sole legal swipes return directly. V9's scaled root,
ordinary inner selection, discount per parent, and greedy final visit
choice apply without root noise or move sampling.

The environment uses the training code's JAX openings and real draw keys.
Simulated draws use a separate native generator seeded from the JAX search
key. Batch reservations and different simulated draws can change moves at
equal visit counts. The time budget is a soft search deadline after warmup,
including host traversal, GPU work, transfers and tree cleanup. A batch in
progress can overrun. A one-million-visit ceiling bounds memory. Actual
game transitions and writing the journal are outside this timer.

### Play and resume

The following example plays the first 20 deals of the V4 benchmark in order.
At 1,850 moves per deal, one second per move takes roughly 10.3 GPU hours
for 20 games or 51.4 hours for 100, before forced-move savings and overhead.
Declare the sample size before starting. A small sample gives a wide interval.

```sh
python -Bu -m scripts.jax_zero.solo_eval run 103 solo-results \
  --seed 791400000 --games 20 --seconds 1 --batch 128
```

For a reproducible fixed search budget, replace `--seconds 1` with
`--simulations 8192` and use a fresh output directory. The example
width and simulation count are provisional until measured on the target GPU.
Repeat the same invocation to resume. A directory lock prevents a second
writer. The evaluator checks configuration and replays the action journals
against the seeded environment before continuing the unfinished game.
Only a partial final line is discarded. Completed moves are never searched
again. Timed reruns can choose different actions as hardware load varies.

* `live.json` tracks the current deal, turn and last decision.
* `deal-*.jsonl` contains one durable record per move with the public
  observation, action, visits, mean gains, timing and outcome.
* `games.csv` and `report.json` are updated after each complete game.
  The report includes score statistics, tile counts, a 95% Wilson interval
  for wins, latency percentiles and search work on non-forced moves.
  Use `complete` to distinguish partial results from the final cohort.

## Batched V4 benchmark

[Gen 31 results and per-game data](../experiments/swipe-v4-g31-s1024/) cover 1,000 deals at 1,024 simulations per move. The frozen V4 model reached 12,288 in 385 games (38.5%).

The [survey of public Threes solvers](../docs/public-solvers/) compares published results, card generators and definitions of a win.

Run on a CUDA host with the existing V4 environment. Pass the saved online run directory and a specific generation. For the Gen 31 experiment, the following command uses the same 1,000 fresh, consecutive deal IDs. Copy the original revision field when resuming interrupted work with identical code.

```sh
python -Bu -m scripts.jax_zero.line_benchmark /workspace/swipe-line-v4/run 31 results \
  --revision c86c995 --seed 791400000 --games 1000 --simulations 1024
```

The evaluator loads the checksummed EMA once, keeps the original BF16 six-block search actor and milestone values, disables root noise and action sampling, and completes every deal. The PUCT exploration coefficient stays at 0.14 within the search. Each game ID determines its opening, then distinct search and game draws at each turn. The opening is the standard nine-tile deal without boosts. The terminal goal is a 12,288 tile.

A search uses exactly the requested number of simulations. The baseline actor can override its visit distribution for a known immediate win. A zero-search benchmark would require the raw policy. Pass zero simulations for a greedy raw-policy control.

The runtime pads to a multiple of 32 and compacts to 256 lanes when at most that many games remain. Finished lanes wait at their final decision until compaction. Only the first terminal move counts. No other games replace finished games. Each atomically published eight-move file contains the inputs, visit probabilities, post-action points, highest ranks, terminal flags and the next stream state. Reusing the same output directory with identical settings replays the saved files before continuing. An interrupted block is recomputed.

## Read the results

* `results/live.json` records the current tick, number of completed games, total valid moves and cumulative milestone counts. During the run these milestones are lower bounds. Early finishers alone give a biased estimate of playing strength.
* `results/games.csv` has one row per requested seed. Ranks 12 through 15 mean 1,536, 3,072, 6,144 and 12,288. First turns are one-based and zero means never reached.
* `results/report.json` includes the settings, model checksum, game summary and CSV digest. The score is the Rust scoring rule applied to the terminal board. Time covers the latest process, including compilation and any recovery.

## Cross-check in Rust

From the checkout containing the verifier, with the entire results directory available locally, run the following in a shell supporting pipefail.

```sh
set -eo pipefail
cargo build --release --example verify_swipe
python -m scripts.jax_zero.benchmark_trace results | target/release/examples/verify_swipe > rust-games.csv
cmp results/games.csv rust-games.csv
```

The exporter drops padding and repeated terminal rows and checks IDs, lengths, the visit-count grid and the recorded CSV digest. Rust checks opening counts, legal swipes, score, tile ranks, terminal status, probability support, consecutive hints and card-counter features. It reconstructs the complete score and milestone table. A tied search choice can match any tied maximum. For the terminal move, only the final score, rank and terminal flag are saved, so the verifier checks existence of a legal matching outcome. This audit checks trajectories against the Rust rules. It cannot prove equality of the random distributions or reproduce the GPU’s model arithmetic.


## Frozen V7 and V8 search comparison

The Gen 12 study pins 2,048 deals starting at 812,800,000, distinct from
the fixed validation deals and self-play. Every arm runs to completion.
The comparison measures playing strength at a fixed simulation count.
Wall time and suitability of the policy targets for training are separate questions.

Run [the controls](search-controls.sh) with argument `12` in the
`swipe-search-g12` checkout. The launcher waits for V8 to stop at the
specified checkpoint. It runs both raw policies, then both stock searches
at 256 simulations per move. Each model uses its native value objective.
The V7 and V8 checkpoint tensor shapes coincide, so the loader checks
the architecture, objective, actor and model checksum before restoration.

Run [the methods](search-methods.sh) in a separate
`swipe-search-methods-g12` checkout under the adjacent workspace.
Each checkout has a `benchmark.revision` file with its commit ID. The
[control](search-controls.conf) and [method](search-methods.conf)
Supervisor jobs run once. The second job waits for the first to finish,
checks that the four reports exist and writes to the same results directory.

The first three alternatives change only the current decision at the tree root.
The tree below that decision keeps the original stochastic PUCT and backs
up point gains with discount 0.995. The model and real draw stream stay fixed.

* **Scaled PUCT** replaces the denominator offset in the root value transform
  with the larger of the original offset and the model's current value.
  This keeps the exploration bonus and visit rule fixed while reducing
  compression when predicted returns are high.
* **Sequential halving** splits 128 visits evenly across legal actions, then
  128 between the two highest-ranked survivors, allowing for forced moves.
  Ranking uses log prior plus (50 + maximum visit count) times the same
  scaled action value. This is a deterministic evaluation variant inspired
  by [Gumbel AlphaZero](https://openreview.net/forum?id=bERaNdoegnO).
  No Gumbel noise is injected. The recorded policy is the softmax of finalist
  scores. The visit-grid check in the V4 trace exporter does not apply to
  this variant or the stratified version.
* **Halving with stratified chance outcomes** first covers all K possible
  immediate outcomes of a swipe if K fits that action's guaranteed first-round
  visits. Each first return gets weight K times its probability, including the
  insertion line, pending bonus candidate and next hint. Their average equals
  the exact one-step expectation under the model. Subsequent visits sample
  normally. If K is too large all visits to that action sample normally.

**Full-tree scaled PUCT** uses the same root selector as scaled PUCT and
applies the transform inside the tree as well. Each node uses its own value
forecast and board score. The transform also applies to the initial value
of an unvisited move. Forced coverage stays at the root. Backups still use
point gains with discount 0.995. Compare directly against root-only scaling
on the same 2,048 deals starting at 812,800,000 with 256 simulations per move.
The stock V8 comparison is also reported.

Run `python -m scripts.jax_zero.root_report results` to regenerate
`paired.json`. The primary comparison is mean terminal score against
V8 stock search. Also inspect early exits, 6,144 reach and wins. Intervals
are approximate 95% paired intervals over deals, unadjusted for multiple
comparisons. A promising change should be checked on fresh deals before
changing training. These experiments leave the original training run paused.
