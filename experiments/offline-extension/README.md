# Continuing the hybrid and Transformer

We resumed all six 24k fits in the [previous comparison](../offline-scale/README.md).
Both architectures have 268,126 parameters. Each continued from its own
weights, Adam first and second moments, update count, and exponential moving
average (EMA). The original training run stayed stopped at Gen 399.

## FP32 results

Mean zero-search scores on the same 2,048 deals, averaged across three
training seeds. The last two columns show average risky decisions with and
without search on the separate tactical panel.

| Model | Updates | Mean score | 1,536+ | Held-out loss | Risky policy | Risky 256 |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 24k | 6,227 | 0.03% | 3.21972 | 229.3 | 29.3 |
| Hybrid | 48k | 9,046 | 0.34% | 3.20553 | 195.7 | 34.0 |
| Hybrid | 96k | 12,066 | 1.25% | 3.19592 | 182.0 | 35.3 |
| Transformer | 24k | 7,713 | 0.36% | 3.20611 | 211.7 | 40.0 |
| Transformer | 48k | 12,968 | 2.62% | 3.19303 | 168.0 | 36.3 |
| Transformer | 96k | 17,339 | 6.07% | 3.18506 | 156.0 | 38.3 |

The Transformer led on all three training seeds at both 48k and 96k.
At 96k its means were 14,221, 22,419 and 15,377. This variation matters
when choosing a training setup. A comparison of single checkpoints can
give a misleading impression of the advantage. More updates improved
greedy play but did not consistently reduce risky choices with search.

![Offline results](comparison.png)

[Per-fit metrics](summary.csv) · [Curves](curves.csv) · [Individual games](games.csv) · [Precision measurements](inference.csv)

## Transformer mixed precision on the RTX 4090

| Measurement | FP32 | BF16 | Throughput gain |
|---|---:|---:|---:|
| Seconds per 1,000 updates, 24k to 48k | 4.324 | 3.217 | 1.34× |
| Positions/s, batch 1,024 | 1,527,309 | 2,159,903 | 1.41× |
| Positions/s, batch 8,192 | 989,818 | 2,084,069 | 2.11× |
| Decisions/s, batch 8,192, 256 simulations | 3,612 | 7,225 | 2.00× |

At 48k, training with BF16 produced almost the same held-out loss
(3.19304 vs 3.19303) and mean score on the 2,048 deals (12,967 vs 12,968).
The smaller 512-deal validation mean was lower (12,523 vs 13,111).
These comparisons cover the second 24k updates only.

Switching inference alone to BF16 on the same 96k weights yielded a
zero-search mean of 17,922 vs 17,339. Across the three seeds the two
precisions agreed on 96.5% of greedy actions and 95.7% of search actions.
Search chose 113 risky actions in BF16 and 115 in FP32 in total.
These differences give little evidence for a strength advantage.
Full-game play with search and end-to-end self-play throughput remain untested.
The BF16 comparison covers only the Transformer. We discontinued the hybrid
BF16 runs after the first fit and excluded that fit from the aggregates.

## Protocol

- The same frozen replay supplied 44,046,125 training positions from
  40,960 games completed during Gen 376–395. The fixed held-out sample
  contains 131,072 positions drawn from 8,192 other games in Gen 396–399.
  All fits use the same sample and the same 0.995 discounted targets.
- Training seeds 401, 402 and 403 determine the initialization and update
  draws. For each seed, both architectures see the same minibatches and
  board transformations. Each step samples 2,048 positions with replacement.
  The first 24,000 updates used the original warmup and decay. A second
  cosine segment starts at 0.00008 at 24k, passes through 0.000064 at
  48k and reaches 0.000016 at 96k. No warmup or optimizer reset is repeated.
  Intermediate checkpoints at 72k serve as recovery points.
- Evaluation uses the EMA weights. Policy scores use zero simulations
  and no exploration on 512 fixed validation deals plus a separate panel
  of 2,048 deals. All stages and seeds reuse the same deals. Reported
  averages give each fit equal weight.
- The 256-simulation test counts decisions where the action adds at least
  10 percentage points of loss probability within four swipes on 1,595
  selected at-risk positions from the Gen 128 early-loss study. These
  counts do not measure full-game scores with search.
- The Transformer BF16 tests isolate two changes. The training comparison
  starts again at 24k from the same three Transformer states, uses BF16 matrix
  multiplies until 48k and evaluates the resulting EMA
  weights in FP32. Master weights, Adam, EMA, normalization and loss stay
  in FP32. The inference comparison takes the original FP32-trained 96k
  checkpoints and changes only the forward pass.
- Inference uses the same 8,192 positions for FP32 and BF16, including
  all 1,595 tactical positions, with the same search keys. Risk counts
  use this larger batch, which can change a few choices relative to the
  1,024-lane tactical evaluator. Agreement and score use all three fits.
  Timings use seed 401 on the dedicated RTX 4090. Search timing measures
  a complete 256-simulation decision with resident inputs and synchronization,
  excluding real-game advancement and replay writing.

## Reproduction

Use the same JAX GPU environment and frozen inputs as the previous study.
The 24k output folders below are the two stages of that study. If all
models were trained together, use the same folder for both inputs.

```sh
python -m scripts.jax_zero.scale_extend data runs pure/runs extended/results
python -m scripts.jax_zero.scale_bf16 data runs pure/runs extended/results extended/mixed/transformer --models transformer-268k
python -m scripts.jax_zero.extension_report . --mixed --plot extended/comparison.png
python -m unittest scripts.jax_zero.test_scale_trial
```
