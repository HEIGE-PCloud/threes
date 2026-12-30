# Transformer initialization and replay refresh

[Plot](comparison.png) · [Checkpoint metrics](summary.csv) · [Loss curves](curves.csv) · [Paired comparisons](paired.csv) · [Games](games.csv) · [Independent games](confirm.csv)

## Results

![BF16 Transformer scores and held-out losses](comparison.png)

On 2,048 deals, continuing from 96k to 384k improved the mean score by
45.5% and more than doubled the 1,536+ rate. Training took another 935
seconds of timed updates. The selected 384k model had both the lowest
validation loss and the highest mean score of the five checkpoints.

| Total updates | Mean score | Median | 1,536+ | Held-out loss | Risky choices |
|---:|---:|---:|---:|---:|---:|
| 96k | 22,403 | 20,934 | 10.84% | 3.181025 | 37 |
| 144k | 24,400 | 22,529 | 13.18% | 3.178370 | 35 |
| 192k | 27,268 | 23,055 | 16.75% | 3.176170 | 33 |
| 288k | 30,862 | 23,922 | 21.09% | 3.172686 | 36 |
| 384k | 32,588 | 25,892 | 22.80% | 3.169969 | 32 |

After refreshing the replay, the three sampling runs gave the following
averages. Tile rates use the independent 8,192 deals. Times are medians
across sampling runs, rounded to the nearest second.

| Extra updates | Original 2,048 | Independent 8,192 | 1,536+ | Held-out loss | Training time |
|---:|---:|---:|---:|---:|---:|
| 0 | 32,588 | 32,593 | 23.03% | 3.169969 | 0s |
| 6k | 33,530 | 33,009 | 23.11% | 3.169846 | 20s |
| 12k | 33,512 | 33,126 | 23.75% | 3.169645 | 39s |
| 24k | 34,130 | 33,591 | 24.02% | 3.169363 | 77s |
| 48k | 34,314 | 34,158 | 24.65% | 3.168836 | 156s |

On the independent deals, 48k beat 12k by 1,032 points (approximate
95% interval +515 to +1,550) and led in all three repeats. The 24k
advantage over 12k was 465 points (−51 to +980). The intervals are
unadjusted for multiple comparisons. The 48k checkpoint wins for one
refresh. Whether additional training is worth the time over many
generations remains open. Continued learning on the existing positions
could account for some or all of the gain. We did not run a control
without a refresh.

## Method

We continued the strongest of the three [96k Transformer fits](../offline-extension/README.md),
seed 402, on one RTX 4090. The model has 268,126 parameters. All continuations
keep Adam's moments, step count, FP32 weights and EMA (0.999). Training uses
BF16 matrix multiplies, 2,048 positions per step and the existing learning-rate
floor of 0.000016. Each update samples with replacement and applies a random
board symmetry. The targets use the original CNN's 256-simulation self-play
and discount of 0.995.

1. Extend the 96k checkpoint on Gen 376–395 (44,046,125 positions from
   40,960 games). Re-evaluate at 96k and measure 144k, 192k, 288k and 384k.
2. Pick the lowest EMA loss on 131,072 fixed Gen 397 positions. Use the
   fixed 512-game mean to break exact ties. Keep Gen 398–399 separate for
   measuring loss on a second fixed sample of 131,072 positions. These
   generations were also held out in the earlier architecture study.
3. Replace Gen 376 with Gen 396 (2,201,984 positions from 2,048 games).
   This simulates one refresh of a 20-generation window. The new data was
   part of the older study's validation pool and had never supplied gradients.
4. From the selected state, run three independent minibatch and symmetry
   streams (1701–1703). Evaluate each at 6k, 12k, 24k and 48k extra updates.
   Within a stream, shorter budgets use the exact prefix of the longer one.
   All three streams share the initialization and the same single replay refresh.

All checkpoints play the same 2,048 additional deals without exploration
or search (IDs 581000000–581002047). This panel differs from the previous
study to reduce selection bias. Gameplay and search use BF16 on EMA weights.
The loss probes use FP32 on EMA weights. The 256-simulation tactical test
counts moves increasing four-swipe loss probability by at least ten percentage
points on 1,595 selected positions. It measures one specific type of error.

To check whether small gameplay differences hold up, we evaluated the
selected initialization and every refreshed policy on 8,192 additional
matched deals (IDs 582000000–582008191). These figures appear in the
confirm columns. All reached columns count games. Training times sum the timed update blocks, including compilation and excluding
probe evaluation, checkpoint writes and gameplay. In paired.csv each row uses
the mean score for each deal across the three streams, then the difference
between the matched deals. Approximate 95% intervals use the standard error
of the within-deal differences on each panel. They describe deal uncertainty conditional on the
fitted policies. They exclude variation across initializations and generations.

## Reproduction

Use the frozen data and 96k outputs of the previous study. The training
command requires a GPU. The report requires NumPy, JAX and Matplotlib.

```sh
python -m scripts.jax_zero.transformer_budget data extended/results budget-384/results
python -m scripts.jax_zero.transformer_confirm budget-384/results budget-384/confirm.csv
python -m scripts.jax_zero.transformer_report budget-384/results experiments/transformer-budget --plot
python -m unittest scripts.jax_zero.test_scale_trial scripts.jax_zero.test_transformer_budget
```
