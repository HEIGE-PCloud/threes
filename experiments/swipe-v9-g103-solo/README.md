# V9 G103 · one game on an RTX 5090

**1,024 simulations took 7.60 ms at the best tested batch width**, down from
288.04 ms in the original one-lane JAX search. For a roughly one-second
decision the best tested width rose to 2,048 leaves, with a median 509,340
simulations. A batch contains candidate positions from a single board.

## Latency at fixed search cost

| Player | Leaves per batch | Median at 1,024 visits | Speedup | Same move as JAX |
|---|---:|---:|---:|---:|
| JAX | 1 | 288.04 ms | 1.00× | 9/9 |
| Native tree + JAX | 1 | 210.24 ms | 1.37× | 9/9 |
| Native tree + JAX | 32 | 11.36 ms | 25.35× | 9/9 |
| Native tree + JAX | 64 | 8.55 ms | 33.70× | 9/9 |
| Native tree + JAX | 128 | 7.60 ms | 37.89× | 9/9 |
| Native tree + JAX | 256 | 8.46 ms | 34.06× | 8/9 |
| Native tree + JAX | 512 | 10.60 ms | 27.18× | 8/9 |

The host tree reserves visits while it assembles a batch and samples its
own chance outcomes. Consequently a fixed number of visits can yield
different actions from sequential JAX. These ratios compare median
latencies. They say nothing on their own about wins.

## Search work with a one-second target

| Leaves per batch | Median visits | Median positions evaluated by the network | Median time |
|---:|---:|---:|---:|
| 32 | 110,380 | 108,793 | 1.002 s |
| 64 | 179,536 | 179,444 | 1.004 s |
| 128 | 279,315 | 279,243 | 1.007 s |
| 256 | 369,163 | 369,024 | 1.009 s |
| 512 | 430,557 | 430,327 | 1.010 s |
| 1,024 | 481,091 | 480,615 | 1.013 s |
| 1,024 repeat | 483,139 | 482,663 | 1.012 s |
| 2,048 | 509,340 | 508,500 | 1.011 s |
| 4,096 | 498,035 | 496,418 | 1.007 s |

All timed configurations chose the same moves on this small panel. Two
choices differed from the 1,024-visit JAX reference, both with a 3,072
tile. The timed sweeps also recorded separate 256-visit JAX references.

At width 2,048 the deepest visited ply ranged from 9 to 16, with a median
of 10. Half a million simulations therefore still spend most of the budget
on alternatives and random outcomes. The median network call time summed
over a decision was 243 ms including transfers. The remaining time includes
host tree traversal, bookkeeping and cleanup. Terminal results and repeated
pending leaves account for differences between visits and model evaluations.

## Protocol

The timing panel uses nine non-forced decisions sampled every 256 turns
from a separate greedy stream starting at ID 1,739,000,000. The largest
tiles were 3, 384, 768, 1,536, two 3,072s and three 6,144s. The positions
are correlated. Use full, independent deals to assess playing strength.
Warmup, JIT compilation, advancing the environment and logging are outside
the measured time. The timer includes the final in-flight batch and tree
cleanup, which explains the small overshoot.

The full-game protocol fixes the first 20 seeds from the
[V4 study](../swipe-v4-g31-s1024/), starting at 791,400,000. The player
uses G103 at a width of 2,048 with a 0.988 s search cutoff to allow
roughly 12 ms for cleanup. A sole legal swipe or immediate win bypasses
search. No training noise or move sampling is enabled.

The code revision is `7366066`. See [setup and recovery](../../ops/BENCHMARK.md#single-game-v9-inference),
[the complete timing table](summary.csv), [Python dependencies](requirements.frozen)
and [checksums](profiles.sha256). The raw JSON in each profile directory
includes the model digest, settings, per-position visits, actions and timing.

```sh
python -Bu -m scripts.jax_zero.solo_eval run 103 profile-fixed --profile-batches 1 16 32 64 128 256 512 --simulations 1024
python -Bu -m scripts.jax_zero.solo_eval run 103 profile-time --profile-batches 32 64 128 256 512 1024 --seconds 1
python -Bu -m scripts.jax_zero.solo_eval run 103 profile-wide --profile-batches 1024 2048 4096 --seconds 1
python -Bu -m scripts.jax_zero.solo_eval run 103 games --seed 791400000 --games 20 --seconds 0.988 --batch 2048
```
