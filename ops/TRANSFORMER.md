# Transformer V1

The original run stopped cleanly at Gen 68, after 139,264 training games
and 3,696,000 optimizer updates including initialization. The Mac recovery
snapshot and the original trainer revision are retained. The two automatic
pull jobs for that host are retired. The operation instructions below cover
the original configuration and any deliberately restored copy.

## Swipe-line initialization data

Use the final 20 generations of completed Transformer games, Gen 49–68.
The training split contains 40,960 games with 54,180,194 positions.
Another 420 whole games with 556,962 positions are held out for loss checks.
Gameplay validation uses separate deals. Each game can span multiple model
versions. Completion generation is the time of admission to replay.

Build the private bundle with Python 3.11+ and NumPy. Use a new destination
outside Git. On the target host install the same module and the zstd CLI.

```sh
python -m scripts.jax_zero.line_bootstrap prepare "$HOME/Threes-Backups/transformer-v1" "$HOME/Threes-Backups/swipe-line-init/transformer-g0049-g0068"
python -m scripts.jax_zero.line_bootstrap verify /workspace/threes-lab/bootstrap/transformer-g0049-g0068
```

Compare the manifest SHA-256 on the two hosts. The bundle contains episode
metadata and original compressed replay with per-file hashes. It excludes
weights, optimizer state and in-flight games. Verification checks every
move's legal policy distribution, episode boundary and final outcome labels.
To pack the inputs on CPU for a new swipe-line model, use the following code.

```python
from pathlib import Path
from scripts.jax_zero.line_bootstrap import load

root = Path("/workspace/threes-lab/bootstrap/transformer-g0049-g0068")
(boards, features), edges, held = load(root)
```

The training arrays contain the first 16 columns as unsigned tile ranks
and the remaining 18 as FP32, including card counts, legal moves, policy,
outcomes and discounted score gain. Generation `g` contributes rows
`edges[g]:edges[g+1]`. Only the training arrays enter the optimizer.
The same data supports comparing different losses and search objectives.
Preparing or verifying the bundle launches no training.

## Original run

This run uses the [Transformer replay-budget study](../experiments/transformer-budget/README.md)
and a separate online directory. Its weights and game data live outside Git.

The [efficiency experiments](../experiments/efficiency/README.md) add optional
self-play inference and simulation budgets in this worktree. Every option is
off by default. Existing production runs keep their original configuration.

## What the trainer measures

Generation zero restores the full state of sampling stream 1703 at 432,000
updates. Seed 402 supplied the original network. Gen 0 has no online games.
A subsequent generation consists of the following stages.

1. Play with the last published EMA on 8,192 persistent lanes using BF16,
   256 PUCT simulations, discount 0.995 and the existing exploration settings.
   Keep excess completions from an eight-tick chunk in order for the next batch.
2. Collect 2,069 completed games. Reserve 21 whole games chosen across the
   collection for the rolling probe. Only the other 2,048 enter training
   and headline self-play statistics.
3. Replace the oldest 2,048 games in a 40,960-game FIFO. The initial window
   contains CNN Gen 377–396. Gen 20 is the first all-Transformer window.
4. Do 48,000 updates of 2,048 positions sampled uniformly with replacement.
   Mix precision only for network compute. Retain FP32 weights, Adam moments,
   EMA and loss reductions. Apply one random board symmetry per minibatch.
   The online learning rate is 0.000016 / sqrt(1 + online_updates / 4800000).
5. Evaluate the EMA without search on 2,048 fixed deals beginning with ID 30000000.
   The first 512 IDs match the previous 134K CNN validation panel.
   Loss uses 131,072 sampled positions each for fixed CNN Gen 398–399,
   train and rolling probes. The rolling probe samples with replacement while
   the held-out pool is small. Each 1,000-step update block also evaluates a
   fixed 8,192-position subset. The raw-vs-EMA comparison uses the full fixed
   probe in FP32.
6. Write a complete generation under staging, hash its files, rename it
   and publish the progress pointer. Carry unfinished games and queued
   completions into the next cycle. A single actor pauses during updates
   to keep recovery at exactly one stream boundary. This changes how much
   collection overlaps training compared to the older CNN pipeline.

The first five cycles produce pilot records with health checks. Training
continues without a generation limit. Startup self-play favors shorter games.
The model version range refers to participation in completed games and
can include several checkpoints. An episode record contains game ID, moves,
score, highest rank, first checkpoint, last checkpoint and held-out flag.
Validation always uses one fixed checkpoint. The 67K CNN archive used 32
simulations at validation. Compare its validation series with care.

The search diagnostic uses 1,595 selected positions without root exploration.
Its risk count measures an increase of at least ten percentage points in
four-move loss probability. The CNN and online target series compare with
previously recorded search policies. They can include exploration.

## Manual search benchmarks

The trainer never schedules full-game search benchmarks. To compare selected
budgets on 256 matched deals, run the evaluator separately on a saved EMA.
For example, from the service directory on the GPU host, use

```sh
g=0050
XLA_PYTHON_CLIENT_MEM_FRACTION=.25 ../.venv/bin/python -Bu -m scripts.jax_zero.v1_eval \
  "run/gen-$g/model.npz" "run/scaling/$g" --budgets 32 128
```

This shares GPU time with any active training. Choose only the budgets needed.
The evaluator skips completed budgets in that directory. Interrupted budgets
start over. The dashboard shows active progress and retains completed results.

## Operate the run

The instance runs the trainer and the read-only dashboard as separate
Supervisor services. The examples assume the working directory configured
in the two service files. Keep the dashboard bound to loopback and reach it
through SSH local forwarding on port 8766. The monitor reads settings,
committed metrics, the live heartbeat, backup confirmation and GPU samples.
It can be restarted independently. The optional legacy JSON file is a list
of archived 67K generation metrics.

```sh
supervisorctl status threes_v1 threes_monitor
cat run/live.json run/progress.json
tail training.log
```

For a graceful stop, create a file named `run/STOP`. After the current
generation commits, the trainer reports Stopped and exits. Move the marker
aside before starting again with `supervisorctl start threes_v1`. A forced
stop loses work since the last committed generation. On restart, an unfinished
staging directory is renamed for inspection. Check disk usage before deleting
any such directory. Numerical failures, checksum errors and a low-disk guard
stop the job for diagnosis. There is no score-based stop rule.

The trainer records its deployed Git revision in `trainer.revision` and
checks its settings on restart. Keep the existing JAX version, the source
replay under `../scale-399/data`, and the sibling GPU Python environment.
A fresh launch requires the exact optimizer checkpoint in `train-v1.sh`.
The archived legacy run supplies the original replay through hard links.
Once Gen 0 has committed, recovery only uses the online checkpoint and
the fixed input data.

## Backups and disaster recovery

The Mac LaunchAgent polls every five minutes when the user is logged in
and the machine can reach the instance. It copies pilot checkpoints and
then new model, state and metrics files every ten generations. Every 25
generations it also transfers the actor snapshot and replay required to
resume at that generation. The latest full snapshot and the latest
downloaded model can therefore differ. A detected stop or failure requests
a full copy at the most recent committed generation. A lost server cannot
provide any further data, so monitor the last full backup in System.

`ops/backup.py pull --help` describes the arguments for a new Mac.
The remote directory must contain the matching `ops/backup.py`. Set
`--cnn` to the verified Gen 399 CNN backup containing Gen 376–399.
The first transfer hard-links the local source files and verifies the
server checksums. Other transfers are incremental and compare SHA-256
before publishing. The pull option `--force` requests an immediate full
snapshot. The server keeps two recent actor snapshots and recent multiples
of 25, 70 replay generations and the last 100 optimizer states plus periodic
states. A disconnected Mac may miss intermediate snapshots.

To reconstruct a portable copy of the latest **full** backup on the Mac,
use a fresh destination and the following command.

```sh
python3 -B ops/prepare_restore.py ~/Threes-Backups/transformer-v1 /path/to/new-directory
```

Transfer the staged tree to the replacement server. Restore the repository
at the revision in `transformer-v1/trainer.revision`, overlay the staged
run, install the matching GPU environment and zstd, then use the service
configuration with paths adjusted for the new host. Keep later, model-only
downloads out of the restored run directory. They have no matching actor
snapshot. The dashboard and backup utilities can be taken from the current
branch head.

## Verification

```sh
python -m unittest scripts.jax_zero.test_v1 scripts.jax_zero.test_v1_monitor
python -m unittest discover -s ops
JAX_PLATFORMS=cpu python -m scripts.jax_zero.v1_smoke SOURCE_DATA INITIAL_STATE
```

The smoke test uses a separate temporary directory, 16 lanes, two search
simulations, small training batches and five checkpoint round trips.
It exercises the integration without changing or evaluating the production run.
