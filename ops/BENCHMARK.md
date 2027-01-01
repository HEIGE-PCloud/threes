# Frozen Swipe-Line benchmark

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
