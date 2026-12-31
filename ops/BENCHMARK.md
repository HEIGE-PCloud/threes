# Frozen Swipe-Line benchmark

[Gen 31 results and per-game data](../experiments/swipe-v4-g31-s1024/) cover 1,000 deals at 1,024 simulations per move. The frozen V4 model reached 12,288 in 385 games (38.5%).

The [survey of public Threes solvers](../docs/public-solvers/) compares published results, card generators and definitions of a win.

Run on a CUDA host with the existing V4 environment. Pass the saved online run directory and a specific generation. For the Gen 31 experiment, the following command uses the same 1,000 fresh, consecutive deal IDs. Copy the original revision field when resuming interrupted work with identical code.

```sh
python -Bu -m scripts.jax_zero.line_benchmark /workspace/swipe-line-v4/run 31 results \
  --revision c86c995 --seed 791400000 --games 1000 --simulations 1024
```

The evaluator loads the checksummed EMA once, keeps the original BF16 six-block search actor and milestone values, disables root noise and action sampling, and completes every deal. The PUCT exploration coefficient stays at 0.14 within the search. Each game ID determines its opening, then distinct search and game draws at each turn. The opening is the standard nine-tile deal without boosts. The terminal goal is a 12,288 tile.

A search uses exactly the requested number of simulations. The baseline actor can override its visit distribution for a known immediate win. A zero-search benchmark would require the raw policy. The evaluator requires a positive search budget.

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

