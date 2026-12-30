# JAX self-play experiment

For the current [Transformer V1 online trainer and dashboard](ops/TRANSFORMER.md), see the run guide.
The earlier command-line trainer runs a CNN with 67,078, 134,156 or 990,542 parameters, public-state simulation, stochastic
PUCT and move selection together. It follows the batched search approach of
[Mctx](https://github.com/google-deepmind/mctx) and the array-based game
environments of [Pgx](https://github.com/sotetsuk/pgx). The implementation
uses JAX directly so every action can have multiple sampled outcomes under
the existing Threes counter and discounted score objective.

## Quick start on one Linux NVIDIA GPU

Run from the project root with Python 3.12 and a CUDA 12 compatible driver.
The standalone bundle includes a frozen generation 5 CNN as `model.npz`.
In a Git checkout supply a discounted CNN checkpoint from an MLX or JAX run
at that path. Omitting `--model model.npz` initializes random weights.

```sh
python3.12 -m venv target/jax-env
. target/jax-env/bin/activate
python -m pip install -r scripts/jax_zero/requirements.txt 'jax[cuda12]==0.6.2'
python -m scripts.jax_zero benchmark --model model.npz --require-gpu \
  --batch 64 --simulations 256 --chunk 4 --repeats 3 --explore
python -m unittest discover -s scripts/jax_zero -t .
```

For CPU tests omit the CUDA extra and `--require-gpu`. The GPU flag rejects
CPU fallback. The benchmark reports the device and times one warmup chunk
(including compilation) separately. It blocks on the final device result.
Each decision counts the requested simulations, including terminal branches.
Compare decisions per second at fixed search budgets. The Rust counter for
leaves excludes terminal branches, so its units differ.

```sh
for batch in 256 512 1024 2048; do
  python -m scripts.jax_zero benchmark --model model.npz --require-gpu \
    --batch "$batch" --simulations 256 --chunk 16 --repeats 8 --explore
done
```

Short benchmarks emphasize openings. Use complete episodes to compare
throughput across all game stages, including long games and replay writing.
The evaluation and training commands require a **new output directory**.

```sh
python -m scripts.jax_zero evaluate target/validation --require-gpu \
  --model model.npz --seed 30000000 --games 512 --batch 512 --simulations 32

python -m scripts.jax_zero train target/experiment --require-gpu \
  --model model.npz --rounds 1 --games 2048 --batch 1024 --simulations 256 \
  --steps 12000 --train-batch 2048 --validation-games 512 --validation-simulations 32
```

## Compare checkpoints at fixed search budgets

Run all selected weights together with exploration disabled. Each model
gets the same deal IDs, opening state and random draws keyed by deal and
turn. Different choices can lead to different legal insertions and hints.
Each game uses a single frozen checkpoint from start to finish.

```sh
python -m scripts.jax_zero.search_trial cnn-134k target/search-trial \
  --generations 25 45 65 --simulations 0 32 256 --games 512 \
  --seed 30000000 --require-gpu
python -m scripts.jax_zero.compare_search target/search-trial
```

The trial uses a parallel lane for each model and deal. It compacts the
remaining lanes as games finish. Device memory depends on the product of
model count, deal count and search budget. Batching models together can
change floating-point rounding, so very close decisions can diverge from a
single-model evaluation. The output contains checkpoint hashes and one
CSV per budget with score, move count and terminal tile rank per game.
An incomplete budget keeps a `.partial` suffix. Do not estimate scores from
the first games to finish because that favors shorter games.

`compare_search` checks deal IDs and writes `summary.csv` and
`differences.csv`. Each difference is the later checkpoint minus the earlier
one at a fixed budget, or the higher budget minus the lower one at a fixed
checkpoint. Tile rates use percentage points. The 95% percentile intervals
use 10,000 paired bootstrap resamples of the deals. They describe sampling
variation for these frozen checkpoints without a multiple-comparison
adjustment. For very rare tiles, inspect counts too. For example, zero
observed wins gives no bootstrap variation.

## Live training dashboard

From another terminal on the training machine, point the dashboard at the existing
run directory. It reads settings, progress and completed generations, including
those whose replay has been pruned. It uses only the Python standard library.

```sh
python3 -m scripts.jax_zero.dashboard cnn-134k
```

For remote training, open a tunnel on your laptop using the SSH options for your host.

```sh
ssh -NT -L 127.0.0.1:8765:127.0.0.1:8765 user@host
```

Visit <http://127.0.0.1:8765/>. Keep the dashboard bound to loopback. The
server has no login. Each open page polls every ten seconds. For live phase
and collection counts, redirect the trainer's unbuffered output to a sibling
file named after the run with a `.log` suffix, such as `cnn-134k.log`. A
sibling `.exit` file indicates a stopped run. GPU readings come from
`nvidia-smi` on device 0 when available. New points appear after validation.
Hover over a plot to compare the same generation across charts. Use the
range selector to exclude the early bias toward short games.

## Continuous self-play

To switch from a validated fixed run, pass its directory as `--from-run`.
Use a new output directory. Set the final generation number with `--rounds`.
The following example keeps 8,192 active games and trains after each 2,048
completions. The original validation seeds and budget must match.

```sh
python -u -m scripts.jax_zero train cnn-stream --require-gpu --continuous \
  --from-run cnn-67k --architecture cnn --batch 8192 --games 2048 --chunk 8 \
  --simulations 256 --steps 12000 --train-batch 2048 --window 24 --prune-replay \
  --validation-games 512 --validation-simulations 32 --rounds 128
```

For a fresh run, omit `--from-run` and optionally supply `--model`. Imported
runs carry the latest validated weights, best ranking, counters, available
recent self-play files and learning-rate schedule forward. The original
directory is read-only. The first new deal uses the next seed after the
validated games. Start at a validation boundary since incomplete games from
the previous process cannot be imported.

A producer thread owns the fixed-width JAX stream. Finished lanes immediately
redeal. The learner takes completions in move order, breaking ties by lane,
and publishes weights after each training cycle. All lanes pick up a new
checkpoint at the next chunk boundary. The queue holds up to one cycle of
completed games plus the chunk being processed. If the learner falls behind,
the producer waits. Both threads share one GPU, so GPU kernels may serialize.
Training and validation never reset live games. At shutdown, unfinished games
are excluded.

- Replay covers up to `--games` times `--window` games (49,152 here). Each
  training sample is uniform over the retained positions. Expired games
  leave at episode boundaries. Only newly created files can be pruned.
- `episodes.npy` records game ID and first and last network versions per
  completed game in replay order. The first group is biased toward short
  games. Compare fixed-seed validation for strength.
- In continuous mode `self_play.seconds` measures time waiting for and
  writing completed episodes. The actor also runs during training and
  validation. Use `cycle_seconds` for end-to-end throughput. The first cycle
  includes first-deal warmup and compilation.
- `--from-run` supports migration from fixed runs. It does not restore an
  in-flight continuous stream.

### Staged search for Swipe-Line self-play

[Experiment 38](experiments/lab-5090/README.md#adaptive-search-for-training)
fits two small ranking functions on recorded positions. The GPU starts
8,192 trees at 256 simulations, extends 2,048 to 512 and extends either
1,024 or 256 of those to 2,048. Each stage continues the exact same random
stream and tree. Only the selected trees are copied into the larger arena.
The random stream for real draws stays separate. The quotas are fixed, so
decisions can depend on what other games happen to be in the batch.

The optional [actor adapter](scripts/jax_zero/line_actor.py) accepts a
completed experiment report. Choose the variant explicitly when creating a
run. This example pins the signed-benefit rule in an existing empty run
directory. Use `line_actor.prepare(root, variant="base")` for fixed 256.

```python
from pathlib import Path
from scripts.jax_zero import line_actor

line_actor.prepare(root, report=Path("results/deep-routing/screen.json"), variant="net")
```

The generation loop calls
`line_actor.collect(root, generation, stream, weights, out)` with a restored
`v1_stream.Games`, current three-pass Swipe-Line weights and a new staging
directory. It checks the pinned `actor.json` on each call. Resume does not
depend on the original report. The actor uses BF16 kernels, noisy root
priors and milestone search with weights 1, 2, 4, 8. Search values use
undiscounted terminal milestone utility. The stored future score still uses
0.995. All moves contribute a normalized visit target, with no extra loss
weight for positions receiving more simulations.

[Experiment 39](experiments/lab-5090/README.md#adaptive-search-for-training)
uses the same first ranking. For a single extension, use its completed
`results/routing-time/screen.json` report with `variant="direct512"`,
`"direct768"` or `"direct1024"`. These send 2,048 boards to the indicated
budget and leave the other 6,144 at 256 simulations. The corresponding
means are 320, 384 and 448. The original two-stage predictor is named
`"learned"` in both reports. Search time depends on the batch sizes and
tree depths as well as these mean simulation counts.

Two single-extension rules need no predictor weights or report. Use
`line_actor.prepare(root, variant="policy768")` for the smallest top-two gap
in the current model's legal move probabilities before root noise. Use
`variant="drift768"` to extrapolate the visit gap from the latest 128
simulations. Both continue the selected quarter from 256 to 768 and reuse
the same tree, exploration noise and keys. A forced action or immediate
win is deprioritized. The quota is fixed even if a batch has fewer than
2,048 contested positions.

This is the collection API only. The Transformer command and zero-search
validation keep their original behavior. No online job is launched by the
experiment or the configuration step.

## Starting the 134K CNN with existing games

The `cnn-134k` model doubles the 67K parameter count. It has 36 channels,
three residual blocks, 14 features per cell and a hidden layer of 200 units.
The following command starts a new generation counter and uses a fresh
range of self-play seeds.

```sh
python -u -m scripts.jax_zero train cnn-134k --continuous --require-gpu \
  --architecture cnn-134k --discount 0.995 --warm-start-replay cnn-stream \
  --warm-start-steps 48000 --seed 91000000 --batch 8192 --games 2048 \
  --simulations 256 --chunk 8 --steps 12000 --train-batch 2048 --window 24 \
  --validation-games 512 --validation-seed 30000000 --validation-simulations 0 \
  --rounds 128 --prune-replay
```

`--warm-start-replay` initializes new weights from the source run's most
recent contiguous completed self-play files, up to the configured game
window. It keeps recorded search policies, reconstructs move rewards from
pre-move boards and terminal scores, and computes discounted returns at
the new discount separately for every game. The source files stay read-only.
The relabeled examples remain in replay until new completions displace them.
The initial checkpoint and update statistics are in `warm-start/`. Generation
1 starts from those weights. Reported generation steps exclude initialization.

The discount applies to tree backups and training returns. The default
for a fresh network is 0.98. Existing checkpoints use their saved discount.
Zero-simulation validation takes the policy's highest-probability legal
action without exploration, tree search or an immediate-win override.
Compare these scores with other policy-only evaluations using the same deals.

## Comparing replay windows

Use `retrain` to start from a saved continuous checkpoint and train on the
same incoming collections with a different replay window. For example, start
from generation 19 and retrain generations 20 through 25.

```sh
python -u -m scripts.jax_zero retrain cnn-stream replay6 --require-gpu \
  --start 19 --end 25 --window 6
```

Generation 20 samples positions from collections 15–20. Generation 21 uses
16–21, and so on. Each step carries forward the trial weights. Training
seeds, learning rates, optimizer resets, update counts, batch sizes and
validation deals and budgets follow the source. Each metrics file includes
the original checkpoint's validation results alongside the new results.
No actor is launched, so this measures learning from identical incoming
games. Measuring how the trial changes future self-play requires a separate
online run.

The source must retain all the required continuous collections until read.
For an active run with pruning, snapshot the files first if they might expire.
The output directory must be new. The trial never edits the source.

## Supervise a continuous training run

The supervisor runs on the training host. Its default mode prints a review
of the latest 36 validated generations. Use a separate process in the same
Python environment to watch a trainer launched with an exit marker.

```sh
python -m scripts.jax_zero.watch_training cnn-134k
# Only when the trainer's shell writes its exit code to cnn-134k.exit
python -u -m scripts.jax_zero.watch_training cnn-134k --watch --successor
```

Use a fresh continuous run with replay pruning and zero-simulation validation.
The launcher must write its actual status to RUN.exit after the trainer
exits. A nonzero or premature exit prevents automatic continuation.
A file lock prevents two supervisors. RUN/monitor.json records the current
phase. Creating RUN/STOP_AFTER_GENERATION cancels a pending handoff or
stops supervised training at a validated boundary. The original trainer
does not read this file. No rental or machine state is modified.

The first decision happens at the original generation limit. Each review
compares the last three 12-generation windows. An increase in the latest
validation mean over either earlier window keeps training going. Secondary
signals can also keep it going. Relative to the preceding 24 generations,
they include a gain above 1.5% in validation median, self-play mean or
median, or mean game length for either mode. Other signals are increases
above one percentage point in 1536 or 3072 rates, half a point for 6144,
or more than one extra win per 12 generations. These are operational
heuristics. The decision and underlying values are saved to review-N.json.

Continuation appends to the original directory, restoring the last model,
replay window, best checkpoint, generation, step totals and training RNG
schedule. The original process discards unfinished lanes on exit. New lanes
start with fresh IDs. The first review after starting an actor skips 12
collections to avoid short-game bias. Further reviews occur every 36
generations without restarting lanes. To conserve space, supervised runs
keep metrics and weights every generation and raw validation replays every
12 generations. A free-space check stops the supervised job below 1 GiB.

### Open-ended training with manual review

For an existing supervised run, request a stop with
`touch cnn-134k/STOP_AFTER_GENERATION`. Wait until `monitor.json` reports
`stopped` and the supervisor exits. Check that the latest checkpoint was
validated. Move the stop marker out of the run directory before resuming.

```sh
python -u -m scripts.jax_zero.watch_training cnn-134k --forever
```

This resumes a stopped supervised run or one paused at a plateau. The
dashboard shows an open-ended run. The internal `rounds` field marks the
next review, which advances automatically. Reviews are informational and
cannot stop the trainer or start a successor. To stop, use the same marker.
Operational checks for disk space, seed exhaustion and errors still apply.

Validation runs every generation. In this mode we keep its metrics without
raw validation replays to limit disk growth. Every generation still saves
weights, metrics and episode IDs, so monitor disk usage. The training replay
window stays bounded. After a restart the earliest self-play results skew
short because all lanes start fresh. Use fixed-deal validation during warmup.

### Optional successor

With --successor, a broad plateau triggers one offline rate trial. This
option targets the 24-collection, 12k-update, 2048-batch configuration.
It trains on 23 retained collections with identical draws and checks loss
on the held-out last collection. The three schedules start at 100%, 50%
and 20% of the usual rate and finish at 20%. A separate 2048-deal greedy
test uses seed 40000000. The original schedule provides a control. Among
the reduced schedules, prefer the flat rate unless the half-rate start
beats it by two paired standard errors on score or 0.0005 on final held-out
loss. Check the control in rate-trial-N/results.json when interpreting
the choice.

The successor starts from the last live checkpoint and full replay,
independently of the experimental weights. It writes its own settings,
metrics and weights under RUN/successor and has its own log. Its rolling
replay lives in /dev/shm through symlinks, so a host restart loses that
replay. Allow 12 GiB free there. To view this run point the dashboard
at RUN/successor. A second broad plateau ends supervision. No 512-search
or larger-model job launches automatically.

## Compare update budgets offline

Use a snapshot of a continuous run started without `--from-run`. For
generation 59 with a 24-collection replay window, retain `settings.json`,
the Gen 58 checkpoint, Gen 59 metrics, and both `episodes.npy` and `self.bin`
for generations 36 through 60. With pruning enabled, copy the oldest
collection before the trainer finishes Gen 60. The source run is read-only.

```sh
python -m scripts.jax_zero.budget snapshot trial --generation 59 --require-gpu \
  --budgets 12000 24000 48000 --interval 1000 --samples 131072
# Plotting requires Matplotlib only on the machine used for analysis.
python -m scripts.jax_zero.plot_budget trial curves.png
```

Each branch starts with identical weights and zeroed Adam moments. It uses
the original training seed, batch size and starting learning rate. The
learning rate decays to 20% over the selected budget, so the shorter
branches have their own schedules. The samples and board symmetries match
at shared update numbers. Only the 16 integer board ranks are stored as
bytes to reduce device memory use. Training still uses float32 inputs.

`curves.csv` contains losses on fixed uniform position samples from the
training window and the next collection. The held-out games are disjoint
by game ID. Component losses are unweighted. Total loss also includes
0.5 times final-score loss and 0.25 times auxiliary loss. `block_mean`
and `last_batch` describe stochastic minibatches during training.
`loss-*.npz` saves sums by validation game and position counts for paired
comparisons. `scores-*.npy` records greedy, zero-search gameplay separately,
using the source validation seeds. A single trial measures one training
cycle. It cannot predict how new self-play data evolves across cycles.

## Isolate Adam resets and learning rate restarts

For a two-cycle comparison starting after Gen 62, keep the same snapshot
format as above. With a 24-collection window, save the Gen 61 checkpoint,
Gen 62–64 metrics, replay files and episode IDs for Gen 39–65, plus
`settings.json`. Take a copy before the live process prunes old files.

```sh
python -m scripts.jax_zero.adam_trial snapshot optimizer --generation 62 \
  --cycles 2 --samples 131072 --block 100 --games 2048 --require-gpu
python -m scripts.jax_zero.compare_adam optimizer
python -m scripts.jax_zero.plot_adam optimizer curves.png
```

This replays Gen 62 from Gen 61 to reconstruct a matched set of weights,
Adam moments and bias-correction age. The saved source checkpoints contain
only weights. All four branches start at the reconstructed checkpoint,
which can differ numerically from the original GPU run.

| Arm | Adam at each boundary | Learning rate within each cycle |
| --- | --- | --- |
| `reset` | Reset | Original linear decay from 100% to 20% |
| `carry` | Keep both moments and age | Original decay |
| `reset_low` | Reset | Constant at 20% |
| `carry_low` | Keep both moments and age | Constant at 20% |

Percentages use each generation's recorded learning rate. The low schedule
also reduces the mean rate. Each arm uses the same rolling windows, random
draws and symmetry transforms. Training probes come from the intersection
of the experimental windows (Gen 41–63). Gen 65 is held out by game ID.
The first five blocks and every fifth block thereafter appear in
`curves.csv`, along with each cycle's start and end. The output also includes
checkpoints, per-game held-out loss sums and greedy scores on matched seeds.
These comparisons hold self-play fixed, so they cannot measure how changing
the optimizer affects future replay quality.

`paired-effects.csv` reports the alternative minus the baseline for each
pair at each endpoint. Negative differences favor the alternative for loss.
Positive differences favor it for mean greedy score. The 95% percentile
intervals use 5,000 paired bootstrap samples of games. Loss is weighted by
the number of sampled positions per game. The intervals quantify variation
across evaluation games only. They omit training-seed variability and have
no multiple-comparison adjustment. `paired-greedy.csv` aligns raw scores by
deal. Plotting requires Matplotlib.

## Million-parameter run

The `cnn-1m` option starts a fresh 990,542-parameter score CNN with 128
channels, three residual blocks, 16 features per cell and a 256-unit hidden
layer. It uses the same action, auxiliary and distributional score heads.
Checkpoint loading infers the architecture from tensor shapes. The original
MLX reader supports only the small model. Use the JAX commands for wide
checkpoints.

```sh
python -u -m scripts.jax_zero train cnn-1m --require-gpu --architecture cnn-1m \
  --seed 80000000 --batch 8192 --games 8192 --simulations 256 --chunk 8 \
  --steps 12000 --train-batch 2048 --validation-games 512 \
  --validation-simulations 32 --rounds 128 --window 6 --prune-replay
```

Here `--batch` is the number of parallel games. Each gradient update draws
`--train-batch` positions. To limit disk use, `--prune-replay` removes each
expired self.bin only after a later generation has finished validation and
recorded its progress. Every checkpoint, validation replay and metrics file
is retained. Omit the flag to retain all self-play data.

A fixed training run starts a fresh replay window and generation counter. Adam
resets each generation and samples equal shares from up to six generations.
The generation directory contains self.bin, model.npz, validation.bin and
metrics.json. Progress advances after validation. The best generation is
ranked by wins then mean score. Runs start fresh from weights, with no
in-place resume. The learner compiles for each combination of replay shapes
and needs room for its replay window in accelerator memory.

## Execution and limits

- Each game has separate random streams for environment and search, keyed
  by game ID and move. Sampling the conditional counter distribution replaces
  pre-shuffling hidden decks. The JAX and Rust generators produce different
  games for the same numeric seed. Keep comparisons across engines statistical.
- The tree has at most one new node per simulation. A key represents parent,
  action, insertion line, bonus choice and revealed hint. A vector comparison
  locates an existing child. Memory is linear in simulations per lane, while
  lookup work per visited node also grows linearly. Traversal and backup use
  masked loops, so long paths can slow a batch. Terminal lanes ignore their
  batched CNN output. No terminal value is bootstrapped.
- One compiled call runs `--chunk` moves with a fixed checkpoint. Finished
  games are replaced immediately. For a finite set of seeds, extra lanes are
  discarded and batches shrink by factors of four near the end. This keeps
  long games in the dataset. Each new batch shape may trigger compilation.
- Python handles files, completed replay chunks, episode labels and metrics.
  Device arrays stay inside the compiled move and simulation loops. The test
  suite checks for Python callbacks and disallows implicit transfers during
  compiled execution. Hardware profiling is still needed to measure XLA's
  internal synchronization, launch overhead and accelerator utilization.
- Training accepts the score CNN only. The 34-float replay format, hint
  encoding, action ordering, discount, score distributions, exploration
  schedule and eight symmetry transforms match the MLX score pipeline.

## Check against Rust and MLX

On the Mac set `GEN` to an existing generation directory and run the MLX
reference export with uv. Run the parity check in the JAX environment.

```sh
uv run --python 3.12 scripts/jax_zero/mlx_reference.py "$GEN" target/reference.npz
python -m scripts.jax_zero.parity "$GEN/validation.bin" --samples 200000 \
  --model "$GEN/model.npz" --reference target/reference.npz
```

The replay check reconstructs one valid draw path for each sampled pair of
successive observations within a game. This checks legal actions, transitions,
hints and counter updates. It does not test draw frequencies or require exact
random-number agreement. Reference predictions and training loss are compared
with floating-point tolerances.
