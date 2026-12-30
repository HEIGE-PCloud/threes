# Fast Expectimax

Build from this branch using the same Rust toolchain as the main checkout.
On macOS, enter the repository's Nix development shell for the Swift bridge.

```sh
cargo build --release --bin evaluate
target/release/evaluate --games 128 --seed 30000000 expectimax --count-cards --depth 3
target/release/evaluate --games 128 --seed 30000000 fast-expectimax --depth 3 --cutoff 0
target/release/evaluate --games 128 --seed 30000000 fast-expectimax --depth-cap 3
target/release/evaluate --games 128 --seed 30000000 fast-expectimax --depth-cap 4
target/release/evaluate --games 4 --seed 30000000 fast-expectimax --depth-cap 8
```

Use a small explicit game count for deep searches. Rayon distributes whole
games across workers. Use `RAYON_NUM_THREADS` to limit CPU usage. Each game
has one search thread and a bounded, 32,768-entry transposition table.

## What the agent searches

- `--depth D` counts the current swipe in D, like the original Rust agent.
- `--depth-cap C` follows [Halfrost's adaptive convention](https://github.com/halfrost/threes-ai/blob/e049f3fd4c4402d8d6fe48979098d7685e6b34a8/ai/ai.go#L284-L304).
  C caps *additional* swipes. At the opening, cap 8 allows four swipes. In
  complex positions it can allow nine. Default cap is 4.
- `--cutoff P` stops on a spawned board if its cumulative probability is
  below P. Default is 0.0001. Use zero with fixed depth for full enumeration.
  The probability includes the revealed future hints and the actual tile
  and edge probabilities. Player choices do not reduce it. Truncated outcomes
  still contribute their full probability times the board evaluation.

The search evaluates each future **visible hint** separately. It maximizes
over swipes after the hint is known, then averages over hidden candidates
and eligible edges. The key includes board, remaining depth, public deck
counter, and path probability when pruning is enabled. Only the current hint
is used when starting without a reconstructible history.

[Halfrost's line features and weights](https://github.com/halfrost/threes-ai/blob/e049f3fd4c4402d8d6fe48979098d7685e6b34a8/utils/utils.go#L194-L247)
are tabulated for rows and columns. A terminal loss scores zero. An immediate
win is taken at every decision node and scores above any live heuristic.
The normal game loop still spawns the pending card and records the actual
Rust score. The original Expectimax prioritizes win/survival and uses the
Balanced heuristic by default. Equal depths need not produce equal moves.

## Paired comparison with the JAX agent

Rust and JAX derive different deals from the same seed. For an actual paired
test, run both Rust agents inside the JAX environment using the helper below.
The Rust child sees only the board and public hint, with one agent per game.
The parent uses the JAX rollout's opening and per-turn draw keys. Different
moves can map the same random numbers to different outcomes.

Use a checkout of `codex/jax-search` (tested with `35b5ac1`) and its Python
environment. This is optional and adds no dependencies to the Rust binary.

```sh
cargo build --release --example paired_moves
export PYTHONPATH=../threes-jax
python experiments/paired.py --games 64 --seed 30000000 expectimax --depth 3 --count-cards > base.csv
python experiments/paired.py --games 64 --seed 30000000 fast-expectimax --depth-cap 3 > cap3.csv
python experiments/paired.py --games 64 --seed 30000000 fast-expectimax --depth-cap 8 --cutoff 0.003 > cap8.csv
```

Use the `seed` column to join these results to the same IDs in a JAX
`search_trial` CSV. Rows arrive in completion order. The `rank` column
encodes 1,536 through 12,288 as 12 through 15. For example, the 6,144 reach
rate is the fraction of rows with rank at least 14. A matched run compares
playing strength only. Timing through this bridge includes synchronization
and Python overhead and should not be used for Rust speed measurements.

## Matched 64-game pilot

[Per-game results](paired-64.csv) cover IDs 30,000,000–30,000,063, the
first 64 IDs of the existing 512-game GPU comparison. The CNN rows come
from the saved Gen 65 run (134k CNN, 256 simulations, discount 0.995,
exploration off). We ran the Rust policies against the JAX draws for these
IDs on CPU. The agent sees the hint but never the resolved bonus card.

| Agent | Mean | Median | 1,536+ | 3,072+ | 6,144+ | 12,288 |
|---|---:|---:|---:|---:|---:|---:|
| Balanced depth 3, counted | 156,525 | 95,134.5 | 59 | 30 | 2 | 0 |
| Fast cap 3, cutoff 0.0001 | 135,303 | 89,470.5 | 57 | 25 | 1 | 0 |
| Fast cap 8, cutoff 0.003 | 332,468 | 252,886.5 | 64 | 48 | 16 | 1 |
| Gen 65 CNN + PUCT | 182,150 | 88,792.5 | 44 | 27 | 9 | 0 |

The last four columns count games reaching at least each tile. The cap-8
agent outscored Balanced on 51/64 and the CNN on 47/64. Its mean paired gain
against the CNN was 150,318 points (95% percentile bootstrap interval
68,860–236,483 using 100,000 paired resamples with NumPy seed 42). This
interval only describes sampling uncertainty on these deals. We changed both
depth and cutoff between the two fast settings, and compute budgets differ.
One win gives little precision about the underlying win rate.

Replay the winning deal with the same setup as above.

```sh
python experiments/paired.py --games 1 --seed 30000062 fast-expectimax --depth-cap 8 --cutoff 0.003
# seed,moves,score,rank
# 30000062,2092,1600905,15
```
