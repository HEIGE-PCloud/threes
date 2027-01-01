# Swipe-Line Gen 12 policy capacity experiment

This offline test asks whether extra parameters improve imitation of search
and greedy play within a fixed update budget. A separate comparison spends
roughly one million parameters in different ways. No arm runs new search or
updates the online V8 checkpoint.

## Initialization

Every student starts from the [V8 Gen 12 EMA](DISTILL.md). The existing
weights remain trainable. Each added hidden unit has a random incoming
projection and zero outgoing weights. The new residual branches also have
zero output projections. Thus the initial action scores are preserved in
exact arithmetic. The runner measures any BF16 differences on the full
held-out position panel before training.

All students use a zero scalar placeholder in place of V8's unused value
branch. Counts include those 161 parameters. This releases 20,576 parameters
for policy experiments within the original budget. These exports are suitable
only for greedy play. They cannot evaluate leaves for a new search.

| Arm | Parameters | Line MLP | Cell MLP | Policy MLP | Addition |
| --- | ---: | ---: | ---: | ---: | --- |
| base | 1,004,994 | 352 | 192 | 64 | V8 policy control |
| 2m | 2,014,146 | 736 | 384 | 128 | wider hidden layers |
| 4m | 3,995,490 | 1,488 | 768 | 256 | wider hidden layers |
| 8m | 7,995,138 | 3,008 | 1,536 | 512 | wider hidden layers |
| head | 1,024,434 | 352 | 192 | 184 | larger policy head |
| attention | 1,024,082 | 352 | 192 | 64 | cell attention after passes 3 and 6 |
| hybrid | 1,024,906 | 352 | 192 | 128 | cell attention after pass 4 plus a larger policy head |
| lanes | 1,023,523 | 352 | 192 | 64 | score the four parallel lines jointly |

The size comparison keeps six passes, 48 residual channels per cell and
160 features per action. It tests the width of the intermediate layers.
Increasing depth or the width of the residual stream is a separate question.

Each attention layer lets all 16 cells exchange messages through four
attention heads. A learned bias depends on the sorted absolute row and
column distances between cells. That gives ten possible offsets, preserving
rotations and reflections. The lane model sees the four 96-dimensional
line vectors together before pooling. It applies the same 48-unit MLP in
both line orders and averages the scores to preserve reflection symmetry.

## Data, optimization and measurement

* Pool all four archived teacher panels for 4,194,304 positions drawn from
  8,192 deals. Targets are ordinary 256-simulation PUCT visit fractions.
  Each input file is checked against its metadata and the teacher digest.
* Fit each model for 6,000 Adam updates of 2,048 positions with replacement.
  The same row IDs and symmetries are drawn in every run. This amounts to
  2.93 samples per position on average. The objective is policy cross-entropy.
  The starting learning rate is 0.000064 with the existing online decay.
  BF16 dense kernels, gradient clipping at 1 and EMA 0.999 are shared.
* Compare the EMA at 1,000, 3,000 and 6,000 updates. The training probe
  reuses the first 64 minibatches before symmetry augmentation. The held-out
  probe uses 131,072 positions from a separate set of 2,048 teacher games.
  KL divergence measures the gap between teacher visit fractions and the
  student's predicted probabilities. Lower is better. The logged training
  loss uses the live model and averages the preceding 1,000 updates.
* Test the original policy and every final EMA greedily on the same 8,192
  fresh deals starting at 882,400,000. The primary outcome is mean score
  paired against the equally trained base. Also count deaths before move
  200, reaching 6,144 and winning at 12,288. Report intervals across deals
  for one training seed. This is a comparison at equal update count. GPU
  time varies, especially for the larger models.

## Running

Use the existing JAX environment and the completed distillation study.
Copy the scripts and this configuration to a new directory alongside the
V8 and distillation workspaces. Record the Git revision in study.revision.
From /workspace/swipe-capacity-g12 on the experiment host, run

```sh
JAX_PLATFORMS=cpu ../threes-lab/.venv/bin/python -B -m unittest scripts.jax_zero.test_line_capacity
cp ops/capacity-g12.conf /etc/supervisor/conf.d/threes-capacity-g12.conf
supervisorctl reread
supervisorctl update threes-capacity-g12
supervisorctl start threes-capacity-g12
```

The runner requires V8 to be stopped. Read results/live.json for progress
and results/report.json for completed games and probe curves. A results/STOP
file pauses the study between training blocks or models. Restarting with
the same revision and inputs verifies finished models and repeats an
interrupted fit from its original initialization.

After the last model has finished, run
`../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_capacity_probe`
to verify the held-out errors and compare moves 1–200, 201–1,200 and the
remainder. The probe restores each saved EMA, recomputes KL and checks it
against the recorded value. It clusters paired differences by game because
positions within one trajectory are dependent. Each stage uses a Bonferroni
adjustment for the seven comparisons to the base. The stages are exploratory.
The probe also disables the added units or branches in each trained model
and counts changes to the greedy action. This checks whether the model uses
the additions. The original parameters have adapted alongside the new ones,
so an ablation measures dependence on those additions. Compare independently
fitted students to assess whether including them helped.

Run `python experiments/swipe-v8-g12-capacity/check.py results` on the archived
results directory to verify checksums, game IDs, statistics and intervals.
The checker uses NumPy and does not need a GPU.

## Independent comparison

After seeing the ordered-line result on the first panel, we added a new test
of the strongest fixed-budget challenger. Choose the highest mean among
head, attention, hybrid and lanes. Freeze this choice and both exported EMAs
before revealing any new scores. Evaluate it against base on 32,768 new
deals starting at 892,400,000. Report the paired mean score difference
on this second panel separately. Win counts and tile rates are secondary.
This addresses selection on the first panel. It still uses one training seed.

Save the analysis commit in confirm.revision and run
`../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_capacity_confirm`.
Read results/confirmation.json after both runs finish.
