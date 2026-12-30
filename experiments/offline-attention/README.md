# Matched offline training on Threes

These runs compare how quickly three randomly initialized models learn from the same frozen self-play. The long-running online trainer kept its own weights, optimizer and replay. It shared the RTX 4090 during the experiment.

| Model | Parameters | Board and context |
|---|---:|---|
| CNN | 134,156 | Existing 36-channel CNN with three residual blocks and broadcast context |
| Transformer | 133,422 | Tile embeddings and three attention blocks |
| Hybrid | 134,922 | Three 3×3 convolutions with a residual connection, projection, then two attention blocks |

Both attention models use 16 board tokens, a global hint and card-count token, learned cell embeddings, signed 2D relative attention biases, four heads, width 64 and feed-forward width 192. The final global token predicts policy and values. All models use the same legal-move mask, targets and loss coefficients.

## Results

| Model | Held-out loss | Policy loss | Gain loss | Fixed mean | Fresh mean | Risky moves, policy | Risky moves, 256 | Inferences/s at 8,192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 3.3299 | 1.1445 | 1.3551 | 987 | 994 | 405.7 | 21.0 | 6.58M |
| Transformer | 3.3100 | 1.1393 | 1.3411 | 1,084 | 1,075 | 388.0 | 26.7 | 1.52M |
| Hybrid | 3.3094 | 1.1321 | 1.3474 | 1,592 | 1,564 | 360.3 | 28.3 | 1.96M |

The hybrid led on both zero-search game panels in all three fits. Its fresh means were 1,410, 1,539 and 1,743. The pure Transformer led on discounted gain loss in every fit. It scored below the CNN on fresh deals for seed 382. With 256 simulations the CNN had the fewest flagged moves each time. All three fits are early in learning. No offline model reached 1,536 on these panels. A longer matched test with full-game search would be needed to judge mature performance.

As a control, the same evaluator scored the live Gen 150 checkpoint at 21,031 on the fixed deals, versus the original 21,042. The evaluation batch shape changed. On fresh deals the checkpoint averaged 19,563. The Gen 128 tactical control reproduced 151 flagged choices without search and 42 with search. Neither control was included in the offline comparison.

![Offline learning curves and gameplay](comparison.png)

## Protocol

- Training used 16,928,186 positions from 16,384 completed games in collections 151–158. The holdout used 4,096 separate games from collections 159–160. The loader checks that all game IDs are distinct. These collections mix online model versions.
- Each architecture started fresh with each of three seeds (381, 382, 383). Each fit used 12,000 Adam updates, batch 1,024, an initial learning rate of 0.0004 decaying linearly to 0.00008, global gradient clipping at 1, and the existing 0.995 discounted score targets. Within a seed all arms use the same draws with replacement and the same spatial transforms. Equal updates do not imply equal GPU time.
- Every 1,000 updates we measured the same 32,768 training and 131,072 held-out positions sampled without replacement. The endpoint was fixed in advance. Validation loss measures the fit to self-play targets. It does not measure game performance.
- Zero-search play uses the highest legal policy probability on 512 fixed deals starting at 30,000,000 and 2,048 separate deals starting at 473,000,000. All nine fits use identical deal IDs. Each lane contributes its first complete game only. A fresh panel is shared across seeds, so the 6,144 outcomes per architecture represent 2,048 distinct deals.
- The tactical test uses the [76 early losses from Gen 128](https://github.com/HEIGE-PCloud/threes/tree/c9fbbed/experiments/early_losses). A risky move increases the minimum attainable probability of losing within four moves by at least 10 percentage points. We evaluate the policy on 27,034 fixed positions. Only 1,595 have any such action, so only those require the extra 256-simulation tests. These boards were selected on another policy's failures. This diagnostic cannot establish full-game search strength.
- Timings use seed 381 weights and JIT-compiled FP32 policy/value inference on resident observations. After warmup, we interleaved nine measurements of 20 batches per architecture at each batch size in random order. Reported rates are medians on the shared GPU. Compilation, simulation and game logic are excluded.

## Reproduction

Use the repository root and a JAX 0.6.2 CUDA environment. The local backup contains the input data and file hashes. The inputs include settings.json, self.bin, metrics.json and episodes.npy in gen-0151 through gen-0160, and positions.npz and risk.csv from the linked tactical study. The latter two files are only needed at evaluation time. See [per-fit metrics](summary.csv) and [learning curves](curves.csv).

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.25
export JAX_COMPILATION_CACHE_DIR="$PWD/target/arch-cache"
python -m unittest scripts.jax_zero.test_attention scripts.jax_zero.test_learn scripts.jax_zero.test_search
for seed in 381 382 383
do
    python -m scripts.jax_zero.architecture_trial data "results/run$seed" --seed "$seed"
    python -m scripts.jax_zero.architecture_eval data "results/run$seed" --tasks policy search
done
python -m scripts.jax_zero.architecture_eval data results/run381 --tasks speed
python -m scripts.jax_zero.architecture_report results --plot
```

The plot needs Matplotlib. Use architecture_trial.load(path, name) for the experiment's checkpoint format. Online weights and deployment code remain separate.
