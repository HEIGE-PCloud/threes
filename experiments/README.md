# Fast Expectimax

Build from this branch using the same Rust toolchain as the main checkout.
On macOS, enter the repository's Nix development shell for the Swift bridge.

```sh
cargo build --release --bin evaluate
target/release/evaluate --games 128 --seed 30000000 expectimax --count-cards --depth 3
target/release/evaluate --games 128 --seed 30000000 fast-expectimax --depth 3 --cutoff 0
target/release/evaluate --games 128 --seed 30000000 fast-expectimax --depth-cap 3
target/release/evaluate --games 128 --seed 30000000 fast-expectimax --depth-cap 4
target/release/evaluate --games 128 --seed 30000000 fast-expectimax --depth-cap 8 --cutoff 0.003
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

## Matched 512-game comparison

[Early-loss analysis](early_losses/README.md) examines the 76 games that
ended before move 500 with Gen 128 and 256 simulations.

[Per-game results](paired-512.csv) cover all 512 fixed validation deals,
IDs 30,000,000–30,000,511. Each CNN played every game with one frozen
checkpoint, exploration off and a discount of 0.995. The last four columns
count games reaching each tile or higher. Both Rust agents use the public
card counter. Compute budgets differ.

| Agent | Mean | Median | 1,536+ | 3,072+ | 6,144+ | 12,288 |
|---|---:|---:|---:|---:|---:|---:|
| Gen 65 CNN only | 11,117 | 8,439.0 | 8 | 0 | 0 | 0 |
| Gen 128 CNN only | 17,722 | 10,701.0 | 30 | 0 | 0 | 0 |
| Gen 65 CNN + 32 PUCT | 26,084 | 22,300.5 | 75 | 4 | 0 | 0 |
| Gen 128 CNN + 32 PUCT | 41,905 | 27,856.5 | 153 | 19 | 1 | 0 |
| Gen 65 CNN + 256 PUCT | 175,708 | 88,602.0 | 356 | 221 | 55 | 1 |
| Gen 128 CNN + 256 PUCT | 197,727 | 89,173.5 | 373 | 235 | 70 | 1 |
| Balanced depth 3, counted | 146,243 | 90,621.0 | 454 | 212 | 14 | 0 |
| Fast cap 8, cutoff 0.003 | 295,158 | 246,183.0 | 498 | 390 | 108 | 3 |

Gen 128 increased mean score over Gen 65 by 59.4% without search and
60.7% at 32 simulations. At 256 simulations the observed gain was
12.5% or 22,020 points. Gen 128 outscored Gen 65 on 276/512 deals.
The 95% paired bootstrap interval for the mean gain was −3,317 to
47,568 points, so this estimate is inconclusive.

Fast cap 8 outscored Gen 128 with 256 simulations on 350/512 deals.
Its mean gain was 97,431 points (95% interval 69,258 to 124,804).
We resampled paired score differences using 10,000 multinomial draws
over the 512 seed IDs with NumPy seed 20261229. This measures variation
across deals for these checkpoints. The deals are reused for validation,
and wins remain too rare to rank agents confidently by win probability.

To reproduce, use the paired Rust commands above with `--games 512`.
The Fast results combine the first 64 IDs with the remaining 448 starting
at 30,000,064. Balanced ran on the server CPU and reproduced all 64 earlier
Mac scores, move counts and highest tiles. For the CNNs, run the following
in the JAX checkout with JAX 0.6.2 and the original checkpoints available.

```sh
python -m scripts.jax_zero.search_trial cnn-134k earlier --generations 25 45 65 --games 512 --seed 30000000 --simulations 0 32 256 --chunk 8 --require-gpu
python -m scripts.jax_zero.search_trial cnn-134k later --generations 128 --games 512 --seed 30000000 --simulations 0 32 256 --chunk 8 --require-gpu
```

The separate Gen 128 policy evaluation averaged 17,722 versus 17,720
in the training dashboard. The two runs shared 511 of 512
(move count, score) pairs. The table uses the frozen search trial
consistently across budgets.

## Matched 64-game pilot

[Per-game results](paired-64.csv) cover IDs 30,000,000–30,000,063, the
first 64 IDs of the existing 512-game GPU comparison. The CNN rows come
from the saved Gen 65 run (134k CNN, 0/32/256 simulations, discount 0.995,
exploration off). We ran the Rust policies against the JAX draws for these
IDs on CPU. The agent sees the hint but never the resolved bonus card.

| Agent | Mean | Median | 1,536+ | 3,072+ | 6,144+ | 12,288 |
|---|---:|---:|---:|---:|---:|---:|
| Balanced depth 3, counted | 156,525 | 95,134.5 | 59 | 30 | 2 | 0 |
| Fast cap 3, cutoff 0.0001 | 135,303 | 89,470.5 | 57 | 25 | 1 | 0 |
| Fast cap 8, cutoff 0.003 | 332,468 | 252,886.5 | 64 | 48 | 16 | 1 |
| Gen 65 CNN only | 12,397 | 8,286 | 2 | 0 | 0 | 0 |
| Gen 65 CNN + 32 PUCT | 23,201 | 18,406.5 | 9 | 0 | 0 | 0 |
| Gen 65 CNN + 256 PUCT | 182,150 | 88,792.5 | 44 | 27 | 9 | 0 |

The last four columns count games reaching at least each tile. The cap-8
agent outscored Balanced on 51/64 and the CNN with 256 simulations on 47/64.
Its mean paired gain against the latter was 150,318 points (95% percentile
bootstrap interval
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

A diagnostic replay cleared the cache before each turn and counted newly
evaluated leaves (including terminal outcomes). The result matched the win
above. The adaptive limit allowed nine swipes on 132 turns. At least one
branch reached nine on 43 turns. Mean leaf depth was 5.71 swipes, counting
the root and weighting each evaluated leaf equally. A four-swipe search
on the same positions disagreed on 241/2,092 actions. Playing that deal
independently with cap 3 and cutoff 0.003 reached 3,072 in 911 moves and
scored 187,236. This one selected win cannot establish an optimal depth.

## Native Rust pilot

Each row covers the same 128 Rust seeds starting at 30,000,000. These
are different deals from the JAX pilot. The last row combines two
consecutive batches of 64. CPU seconds are aggregate user time from
the shell on one Mac, with concurrent work. Treat timing as approximate.

| Search | Mean | 1,536+ | 3,072+ | 6,144+ | 12,288 | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Balanced depth 3, counted | 146,679 | 113 | 56 | 4 | 0 | 383 |
| Fast fixed depth 3, cutoff 0 | 77,166 | 83 | 15 | 0 | 0 | 11 |
| Fast cap 3, cutoff 0.0001 | 185,085 | 118 | 71 | 7 | 0 | 442 |
| Fast cap 4, cutoff 0.0001 | 280,340 | 123 | 94 | 25 | 0 | 4,252 |
| Fast cap 8, cutoff 0.003 | 278,495 | 124 | 93 | 22 | 1 | 1,444 |

At fixed depth 3, the new search used about 1/26 of the CPU time per
move but played much weaker games. With adaptive depth, cap 8 at 0.003
used about a third of the CPU time of cap 4 at 0.0001 for a similar mean.
The 6,144+ count varied from 5 in the first 64 games to 17 in the second.
The observed win count is too small to distinguish these policies reliably.

At cap 8 with the default cutoff of 0.0001, the four individual timing
runs starting at seed 30,000,000 used 351, 463, 129, 635
user CPU seconds per game in seed order. At that small sample's average,
1,000 games would take roughly 110 CPU hours. Game length
and hardware matter substantially. This estimate applies only to our
Rust agent and these four games.

### Server timing on the same native seeds

On an AMD EPYC 7642 host with a 23.04 CPU quota, Rust 1.100.1 and
`RAYON_NUM_THREADS=16`, we ran the two commands below in sequence.
Training and the CNN benchmark shared the host. The Rust process used
only CPUs. Wall time includes process startup and excludes compilation.

```sh
export RAYON_NUM_THREADS=16
target/release/evaluate --games 128 --seed 30000000 expectimax --count-cards --depth 3
target/release/evaluate --games 128 --seed 30000000 fast-expectimax --depth-cap 8 --cutoff 0.003
```

| Search | Mean | Median | Elapsed | User CPU | Games/s |
|---|---:|---:|---:|---:|---:|
| Balanced depth 3, counted | 146,679 | 90,039 | 42.48 s | 628.57 s | 3.01 |
| Fast cap 8, cutoff 0.003 | 278,495 | 247,611 | 157.25 s | 2,326.09 s | 0.81 |

The two mean scores and tile counts matched the Mac runs above. On the
M1 Pro, Balanced took 49.28 s elapsed, so the server completed about 16%
more games per second in these runs. The Mac's cap-8 batches overlapped
other CPU benchmarks, which makes their wall times hard to compare.
