# How much of the V8 search target is predictable?

Use the frozen V8 Gen 12 checkpoint with the original PUCT implementation,
discount 0.995, BF16 inference, no root noise and greedy play. All models and
datasets are identified by SHA-256. Online training stays paused.

## Repeated decisions

Take the 131,072 held-out positions from [the policy study](DISTILL.md),
including board, next hint, card counters and turn. The source contains a
uniform sample of positions from 2,048 conventional 256-simulation games.
Each position is identified by deal and turn. Games with more moves contribute
more observations. The panel is fixed across all three budgets.

1. Reconstruct the original random keys on the first 2,048 sampled boards.
   Require exact equality of all four visit counts at 256 simulations.
2. Run eight searches per position with independent random streams derived
   from repeat ID, deal ID and turn. Each starts with a new tree. Within each
   repeat, record the same tree at 256, 512 and 1,024 simulations. Resuming
   the tree preserves every earlier simulation. Tie breaks and immediate
   wins follow the stock player.
3. Measure disagreement over all 28 unordered pairs of independent searches.
   For changes across budgets, compare both nested decisions and all 56 pairs
   of different streams. When additional simulations change the move, ask
   what fraction of the other seven streams pick the new move at each budget.
4. Compare the recorded distributions with V8 and the [frozen 1M and 8M
   students](CAPACITY.md). Only the original V8 model searches. These
   students were trained on 256-simulation targets from separate games.

Report the first 200 moves, moves 201–1,200 and moves 1,201 onward separately.
Confidence intervals use the deal as the independent unit. Repeats and
positions within a deal are kept together. Interval arrays give the estimate
and approximate 95% lower and upper endpoints, with no adjustment for multiple
comparisons. They quantify sampling variability for the fixed weights and
search procedure. They do not account for retraining or changing the rules.

## Estimating target noise

For a fixed position and budget let Q be a random vector of normalized
search visits, μ its expectation over simulation draws, and p a fixed
policy prediction. Each KL divergence uses natural logarithms.

    E KL(Q || p) = E KL(Q || μ) + KL(μ || p)

The first term persists even for a perfect predictor of the average target.
We estimate its scale with two calculations over the same eight draws.

* **Empirical center.** Average KL from each draw to the eight-draw mean.
  The exact sample decomposition subtracts the KL of that mean to p from
  the observed error. Averaged over possible repeat sets this underestimates
  the noise by the expected KL of the sample mean to μ.
* **Leave one out.** Average KL to the mean of the other seven draws.
  Independence adds the expected KL from μ to the seven-draw mean. This
  overestimates the noise in expectation. PUCT covers every legal action
  at these budgets and immediate wins are deterministic, so the support
  is shared across repeats.

These are two estimators with opposite biases in expectation. The span
between their observed values is neither a confidence interval nor a
guaranteed bound for one realization. The reported percentages divide
the mean noise estimates by the mean model error on the same positions.

Squared probability error supplies a separate check. The variance summed
over the four moves, using a divisor of seven, is unbiased for the expected
squared gap between a single target and its mean. This also equals half the
mean squared distance between pairs of independent targets. The percentage
is the ratio of this estimate to the policy's mean squared error. Results
for squared error and KL should be interpreted on their own scales.

## Completed games

The [benchmark](BENCHMARK.md) reuses the verified 256-simulation control.
Run 512 and 1,024 simulations on the same 2,048 consecutive deals beginning
at 812,800,000. Real game draws and simulated draws use separate keys.
Policies may follow different trajectories as soon as their decisions differ.
The primary outcome is mean terminal score. Pair all comparisons by opening
deal, including the optional 256-simulation root-scaling and sequential
halving controls. Those controls change the algorithm. Only standard PUCT
is used for the simulation-count sweep.

## Reproduction

Use a separate /workspace/swipe-noise-g12 directory on the experiment host.
Copy the scripts directory, ops/noise-g12.sh and ops/noise-g12.conf from the
recorded revision. Write its hash to study.revision. Keep the completed V8
run and the search, distillation, and capacity study directories alongside it.

```sh
cp ops/noise-g12.conf /etc/supervisor/conf.d/threes-noise-g12.conf
supervisorctl reread
supervisorctl update threes-noise-g12
supervisorctl start threes-noise-g12
```

The worker writes complete repeats with checksums in results/manifest.json,
then evaluates the two larger budgets in sequence. The active game files
are results/v8-g12-s512/live.json and results/v8-g12-s1024/live.json.
Read only completed report.json files for scores. Restart the same revision
to reuse completed repeats and gameplay chunks.

Run the student predictions once with the analysis scripts. The independent
checks below use NumPy and work from an archive of the resulting files.

```sh
../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_noise_students
python -m scripts.jax_zero.line_noise_report results > noise.json
python -m scripts.jax_zero.line_noise_report results --methods \
    --control ../swipe-search-g12/results/v8-g12-s256 > games.json
```

For the repeatable fraction of a change between budgets, take the difference
between the two visit vectors from each nested tree. The average dot product
between differences from distinct repeats estimates the squared length of
the true mean change. Divide by the mean squared length of individual
changes. Equivalently, subtract the sample variance of the differences from
their mean square before dividing. This preserves the dependence between a
search and its own prefix.
