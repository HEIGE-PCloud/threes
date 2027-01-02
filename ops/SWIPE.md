# Swipe-Line V1 on the 5090

The [training plan](../experiments/lab-5090/next-run.md) describes the comparisons and the Gen 10 review. The training process runs continuously unless stopped. No archived lab worker, chat automation or automatic benchmark is needed.

## Training

The server uses `/workspace/swipe-line-v1` as the checkout directory. The adjacent `threes-lab` directory provides the existing JAX environment and the immutable `bootstrap/transformer-g0049-g0068` dataset. The trainer checks the manifest digest and every replay split. Generation zero starts from fresh weights.

Deploy the code at the revision in `run/settings.json` and record the full revision in `trainer.revision`. The [Supervisor configuration](swipe-trainer.conf) starts [the launcher](train-swipe.sh) and logs to `trainer.log`. Inspect it with `supervisorctl status threes-swipe`. A STOP file in the run directory requests a clean stop at the next generation boundary. Move that file aside before starting the process again. Supervisor leaves a failed trainer stopped so the failure can be investigated. The trainer checks the settings, actor, optimizer age, current snapshot and each replay file before continuing.

The first training block includes compilation. Validation uses zero search and the 2,048 fixed deals starting at 30,000,000. The checkpoint stores deal IDs, moves, scores and largest tiles in `validation.npy`, and prediction diagnostics in `metrics.json`. Each later generation admits 2,048 new games and sets aside 21 games. Its self-play scores describe games finished during the collection interval. Several versions can have played each game.

### Validation baseline

The initial checkpoint averaged 82,621 points with a median of 69,882. Transformer V1 Gen 68 averaged 80,071 on the same 2,048 deals. The estimated difference was +2,550 points with a 95% paired bootstrap interval of −1,713 to +6,739. Both models had zero wins. The interval uses 10,000 resamples of the differences in paired scores with NumPy seed 2612.

The [opening export](../scripts/jax_zero/line_openings.py) reproduces the EMA predictions for these deals without additional search. The separate `gen0-openings.npz` archive includes the game table, initial observations, legal policy probabilities, predicted future gain and final score, seven tile probabilities and survival probabilities. Keep it outside the immutable checkpoint.

## Monitoring

The Mac serves [the dashboard](http://127.0.0.1:8769/) through `local.threes.swipe-dashboard`. The service runs [lab_dashboard.py](lab_dashboard.py) with `--swipe`, [swipe.html](swipe.html) and an SSH feed from [line_feed.py](../scripts/jax_zero/line_feed.py). The Mac limits access to loopback and the configured private subnet. The server exposes no public web listener. The last sample stays available during a disconnection and is marked cached after 35 seconds. Reload the browser to pick up HTML changes.

The GPU-hours axis sums completed generation durations. This includes compilation, data preparation within each generation, validation and checkpoint writes. The comparison with Gen 0 excludes its initialization time. Live fit estimates use consecutive updates to avoid charging the initial compile to every block.

## Backups and recovery

The Mac agent `local.threes.swipe-backup` checks for a published generation every 90 seconds. It runs [backup.py](backup.py) in pull mode with `--source` pointing to the separate, verified initialization directory. The original replay stays in `~/Threes-Backups/swipe-line-init/transformer-g0049-g0068`. The new run lives in `~/Threes-Backups/swipe-line-v1`. Check `verified.json` for the most recent recoverable generation. The server receives an acknowledgement after checksum and optimizer-age checks. When the Mac is disconnected, unacknowledged snapshots stay on the 5090. Low disk space stops training at a generation boundary.

To recover on an empty server, use the matching trainer revision, JAX environment and original replay. Copy the backed-up `settings.json`, `actor.json` and `progress.json` to a fresh run directory. Include generations 0 through the verified generation, excluding any newer, partially transferred generations. Keep all generation metadata, the current state and actor stream, and at least the latest 20 online replay groups. Keep local service scripts, logs, credentials and dashboard caches on the Mac. If restoring an older copy, use a separate backup destination so the newer backup stays intact.

The GPU test for legacy CNN optimizer continuity can use `XLA_FLAGS=--xla_gpu_deterministic_ops=true` in the test process. The original revision and the new revision both showed small gradient-norm differences with default CNN kernels. The Swipe-Line save and restore test compares the next optimizer and actor outputs exactly under the normal training configuration.

## Offline capacity comparison

With online training stopped, the [offline service](million.conf) runs from
`/workspace/swipe-million` and reads the frozen Gen 134–163 replay in
`../swipe-line-v1/run`. Its output directory is `results` in the offline
checkout. Start the service with `supervisorctl start threes-million`.
The service exits after both final evaluations. The existing dashboard reads
the separate result files through the SSH feed. An unchanged Gen 163 in
the online section is expected.

The [runner](../scripts/jax_zero/line_million.py) verifies the replay
hashes, episode boundaries, outcomes and training split. It fits fresh
models with the same sequence of 2,048-position minibatches and symmetries.
The 3-pass control uses width 32 and a 224-unit line MLP. The 6-pass model
uses width 48 and a 352-unit line MLP. Both use BF16 dense products, FP32
Adam state, an EMA of 0.999 and the 0.25 score loss weight. Both use the
offline initialization schedule, with a 2,000-step warmup to 0.0004 and a
floor of 0.000016 from 96,000 updates onward.

The study alternates models at 48k, 96k, 192k and 384k updates. Every
checkpoint includes Adam and EMA state. Restarting the service resumes
from the last recorded checkpoint for each model and reruns any unfinished
evaluation. Each checkpoint plays 2,048 fixed evaluation deals greedily.
Both 384k checkpoints also play those deals with 256 simulations per move
using the V1 milestone weights and no exploration. Evaluation games are
never used as training examples.

The curves use the same 16,384 held-out positions throughout. Checkpoint
measurements use 65,536 positions overall and 32,768 each from the first
400 moves and from move index 1,200 onward. The checkpoint files and
per-game arrays live beside `report.json`. The study has one training seed.
Paired intervals describe uncertainty across deals. A result on frozen
replay leaves stability under rolling online replay untested.

## Swipe-Line V2 online

The [V2 service](swipe-v2.conf) runs [line_online.py](../scripts/jax_zero/line_online.py) from `/workspace/swipe-line-v2`. It uses revision `498a056` and the full `../swipe-million/results/large-384000.npz` checkpoint on the 5090. The checkpoint includes the FP32 raw weights, Adam moments, EMA weights and step counter. The initial model is the six-pass network with 1,003,963 parameters. The original V1 service stays stopped.

Gen 0 evaluates the imported state without any updates. On the 2,048 zero-search deals starting at seed 30,000,000 it averaged 175,789 points and reached 12,288 three times. The offline screen used a different seed range. V2 self-play starts from fresh deals at 1,801,000,000. Each generation admits 2,048 games plus 21 held out, trains for 48,000 updates, and validates the new EMA network without search. Self-play continues across generation boundaries at 256 simulations per move. The score loss weight stays at 0.25. The online rate starts at 0.000064 and decays continuously from the imported age, using the 4× multiplier.

Rolling replay starts with 30 complete V1 groups, Gen 134–163. One group is replaced each generation. The fixed diagnostic positions always come from the V1 holdout, while the recent probe uses the current window of held-out games. A restart needs the V1 bootstrap files for the fixed probe even after the first 30 generations. Preserve `hashes.json`, `episodes.npy` and `replay.zst` for each bootstrap group.

The Mac uses the same dashboard launch agent with `--swipe-v2` and the same backup agent with source `~/Threes-Backups/swipe-line-v1`, destination `~/Threes-Backups/swipe-line-v2` and remote `/workspace/swipe-line-v2`. Keep both backup directories. To restore a published V2 checkpoint, use the V2 settings, actor, progress and generation metadata, the latest full checkpoint and the last 30 replay groups. The trainer checks the optimizer age against 384,000 plus 48,000 times the generation. An existing V2 checkpoint takes precedence over the offline file. To stop at a generation boundary, create `run/STOP` in the V2 directory. Remove the marker before deliberately restarting the service.

## Swipe-Line V3 synchronous training

The [launcher](train-swipe-v3.sh) runs [line_sync.py](../scripts/jax_zero/line_sync.py) under [Supervisor](swipe-v3.conf) in `/workspace/swipe-line-v3`. Copy the deployed Git revision to `trainer.revision`. Start only after the V2 trainer has exited. Use `run/STOP` to stop after a completed generation.

Gen 0 imports the original large 384,000-step state including Adam and EMA. V3 uses the same 2,048 fixed validation games as V2, with no search. It copies the original diagnostic holdout sample into Gen 0. That sample never enters training. The model and training objective are unchanged.

For update N, freeze EMA checkpoint N−1 and deal 4,096 games starting at 1,801,000,000 + 4,096 × (N−1). Each decision uses 256 simulations with exploration. Shrink the batch as games finish. Every game contributes all its positions through its first terminal move. Train on two independent permutations of just these positions. Each epoch has as many batches as needed with at most 2,048 positions apiece. Spread any padding evenly, mask it out of loss and skip empty updates. Preserve the optimizer, its global step, continuous learning rate schedule and EMA. Save the per-game summaries but no replay or unfinished game state. A restart retries any interrupted generation from the last published checkpoint.

The dashboard uses `--swipe-v3`. Its self-play chart identifies the **playing** checkpoint. The corresponding training diagnostics and greedy validation use the resulting checkpoint one number higher. The fresh before and after loss uses the same sample from the training games, while the fixed probe is held out. Opening crowding includes games that ended by move 50. Both opening rates use all 4,096 games in the denominator.

The Mac backup uses `--remote /workspace/swipe-line-v3` and a new destination `~/Threes-Backups/swipe-line-v3`. The legacy source argument is unused for V3. Restore the run metadata and all generation directories through the latest verified generation. No earlier run or replay files are required to resume. The backup checks the optimizer age against the sum of the actual per-generation update counts computed from game lengths.

## Swipe-Line V4 continuation

V4 inherits V2 generations 0–20, including the Gen 20 actor stream, optimizer
and 30-group replay window. Keep the V2 archive intact. In an empty
`/workspace/swipe-line-v4/run`, copy the immutable V2 generation directories
and the top-level `actor.json` and `progress.json`. Omit the old settings,
STOP marker, lock and backup acknowledgement. Deploy the committed code with
its SHA in `trainer.revision` and install [the V4 service](swipe-v4.conf).
The launcher verifies the V2 Gen 20 manifest and refuses a fresh start.
It still reads V1 Gen 134–163 for the original validation set and the
remaining bootstrap replay.

Gen 21 is the first V4 round. It starts at step 1,344,000 and ends at
1,356,000. Each subsequent round adds 12,000 optimizer steps. The learning
rate still uses the original 384,000-step origin. The dashboard uses
`--swipe-v4` and the same URL. Seed the separate Mac backup with the
verified V2 history, then run the V4 backup script with the same V1 source.
Restore subsequent checkpoints using V4 settings and its trainer revision.

## Swipe-Line V5 continuation

V5 starts at **Gen 32**, from the published V4 Gen 31 state at optimizer step
1,476,000. It keeps the six-pass network, Adam moments, EMA, continuous rate
schedule and all 8,192 active games. Each round collects 4,096 completed
training games and holds out another 42. Search uses 256 simulations per move
with exploration. Each fit takes 12,000 updates of 2,048 positions sampled
with replacement. Validation uses the same 2,048 deals without search.

Replay holds 16,384 training games. At startup, pair adjacent V4 groups from
Gen 24 through 31 in chronological order. Each new generation replaces one
pair. Holdouts follow the same boundaries and stay separate. The fixed loss
probe still uses held-out V1 positions, so retain the original V1 Gen 134–163
source. A game can span multiple actor versions even after the transition.

| Checkpoint | V4 replay files required | V5 replay files required |
|---|---|---|
| 31 | 24–31 | None |
| 32 | 26–31 | 32 |
| 33 | 28–31 | 32–33 |
| 34 | 30–31 | 32–34 |
| 35 onward | None | Latest four |

For the initial deployment, use a separate `/workspace/swipe-line-v5/run`
with the immutable V4 generation directories, `actor.json` and `progress.json`.
Leave V4 stopped. The [launcher](train-swipe-v5.sh) uses `--v5` and reads the
deployed revision from `trainer.revision`. The [service](swipe-v5.conf) runs
continuously. A `run/STOP` file requests a stop at the next published boundary.

The dashboard uses `--swipe-v5`. The Mac backup uses the existing V1 source,
the remote directory `/workspace/swipe-line-v5` and its own destination
`~/Threes-Backups/swipe-line-v5`. Seed the local history from verified V4
snapshots, then force a verified pull to get the V5 settings and acknowledge
the initial checkpoint. Only backed-up files are eligible for pruning.

For recovery, restore the matching revision, V5 settings, progress and actor
metadata, all generation metadata (including the Gen 20 and 31 manifests),
the latest complete checkpoint and the replay files above. Keep the original
episode tables with each replay. The trainer checks the optimizer step,
cumulative deal count, active games and pending completions before resuming.

## Swipe-Line V6 · final score

[The V6 service](swipe-v6.conf) runs [the launcher](train-swipe-v6.sh)
from `/workspace/swipe-line-v6`. The deployed trainer revision is
`e13b163`. Save the full SHA in `trainer.revision`. V5 stays in its own
directory with its stop marker intact.

The six-pass backbone has 994,786 parameters including four move logits
and one linear value. Optimize visit cross-entropy plus mean squared error
on final score divided by 1,594,323 (the points from a 12,288 tile).
Predictions and targets can exceed one. The learner takes the recorded
terminal score from replay column 32 on every move. It ignores the old
discounted gain and auxiliary labels. PUCT uses the normalized value
directly, including the actual full score on terminal boards. Every
ancestor receives that same estimate without intermediate rewards or
discounting. Root exploration and the 256-simulation budget match V5.

Gen 0 initializes weights, Adam and EMA from scratch. Use the full V1
Gen 134–163 dataset, seed 42162 and the original 384,000-update offline
schedule. Initialization saves a local recovery point on the trainer
every 24,000 updates. A restart reads `initial-fit.json` and verifies
the referenced state. The online run carries forward the optimizer and
EMA and starts a fresh stream of 8,192 active games. The first four replay
groups pair V1 generations 156–157, 158–159, 160–161 and 162–163.
Each round replaces the oldest group with 4,096 completed training
games and 42 separately held-out games. At Gen 4 all replay is V6.
Each online generation adds 12,000 updates at batch size 2,048.
The fixed holdout always comes from V1. Greedy gameplay validation
uses the same 2,048 fixed deals as V5.

The Mac dashboard runs with `--swipe-v6` at the existing address.
It shows MSE and policy loss separately. The backup agent uses
`~/Threes-Backups/swipe-line-v6`, the same V1 source as V5 and
`--remote /workspace/swipe-line-v6`. Generation backups start after
Gen 0 has been validated and published. Restore V6 metadata, the latest
complete checkpoint and up to four recent V6 replay groups alongside
the original V1 initialization data. Use `run/STOP` for a clean boundary.

## Swipe-Line V7 · nonlinear heads

The [V7 service](swipe-v7.conf) runs [the launcher](train-swipe-v7.sh)
from `/workspace/swipe-line-v7` on the 5090. The trainer revision is
`0b4eb817e27e240c95466a2c9b0102100cf7261f`. Keep its SHA in
`trainer.revision`. V6 stopped after Gen 12 and has a separate Mac backup.

V7 has 1,025,570 parameters. All four directions use the same 160 → 64
GELU projection and scalar policy readout. Value uses a separate 160 → 128
GELU projection on each direction, then averages the four vectors before
the scalar readout. The loss, normalized terminal score, undiscounted
backups and 256 simulations per move are unchanged from V6.

Gen 0 starts with fresh weights, Adam and EMA. It uses all 30 V1 groups
from Gen 134 through 163 for 384,000 updates, with separate whole-game
holdouts. The fixed probe uses the original holdouts throughout the run.
Online replay starts with V1 Gen 144–163. Each round replaces the oldest
group with 2,048 finished games and holds out another 21. The 20 groups
contain 40,960 training games. Gen 20 is the first fully V7 window.
The 8,192 active games can span multiple checkpoints, so completion groups
can contain moves made by older models.

Each round runs 12,000 optimizer updates with a batch of 2,048 positions.
The EMA checkpoint plays 2,048 fixed validation deals without search.
The dashboard uses `--swipe-v7`. The Mac backup uses the V1 source,
`--remote /workspace/swipe-line-v7` and its own destination
`~/Threes-Backups/swipe-line-v7`.

If initialization is interrupted, restore the matching `initial-fit.json`
and `initial-<step>.npz` with the actor and settings files. After Gen 0,
restore the latest complete checkpoint, run metadata and up to 20 most
recent online replay groups. Both paths require V1 Gen 134–163. Only
acknowledged backups are eligible for pruning. Use `run/STOP` to stop
at the next generation boundary.

## Swipe-Line V8 · discounted score gain

The [V8 service](swipe-v8.conf) runs [the launcher](train-swipe-v8.sh)
from `/workspace/swipe-line-v8` on the 5090. The deployed trainer revision
is `31bc9490ae456f97cffa74e7e2afd3cc886b8f18`. Keep that full SHA in
`trainer.revision`. V7 remains stopped at Gen 71.

V8 initializes the same 1,025,570 parameters as V7 with fresh weights,
Adam and EMA. The four policy logits learn the search visit distribution.
The fifth output predicts discounted future score gain. For board score
`S[t]` the return is `G[t] = S[t+1] - S[t] + 0.995 * G[t+1]`. Terminal
continuation is zero. The last swipe includes the inserted tile. The
trainer checks replay column 33 against this recurrence in both splits.

The loss adds policy cross-entropy and MSE on `G[t] / (25000 + S[t])`.
The positive floor keeps opening labels on a useful scale. Search converts
each leaf back to points using that leaf's score and clamps negative gain
estimates to zero. Backups use the same recurrence as replay. Selection
uses the original CNN exploitation term `Q / (Q + 128 + S[t] / 12)`,
plus the prior exploration bonus. Validation still reports actual game scores.

Gen 0 fits the V1 Gen 134–163 replay for 384,000 updates. Recovery points
are written every 24,000 updates. Online play starts with V1 Gen 144–163
in replay and replaces one group per generation. Each group adds 2,048
completed training games and 21 holdouts. There are 8,192 active games,
256 simulations per move, 12,000 updates at batch size 2,048 and 2,048
fixed validation deals without search. The Adam and EMA states persist.

The Mac dashboard uses `--swipe-v8`. The backup destination is
`~/Threes-Backups/swipe-line-v8` with the same V1 source as V7. Restore
the matching revision, V8 metadata, latest complete checkpoint with actor
stream, up to 20 recent V8 replay groups and the original V1 source files.
For an interrupted Gen 0 use `initial-fit.json` and its matching state file.
The generation backup agent begins transferring after Gen 0 publishes.
Create `run/STOP` for a stop at a generation boundary.

## Swipe-Line V9 · root-scaled PUCT

The [V9 service](swipe-v9.conf) runs [the launcher](train-swipe-v9.sh)
from `/workspace/swipe-line-v9` with initial trainer revision
`c762d11f239c2a183b286ef46d9543b7273f2505`. V8 stays stopped.
V9 inherits Gen 0–12 as read-only history. The Gen 12 manifest pins
the EMA, Adam state at step 528,000, replay and streams. The first new
checkpoint is Gen 13. Leave the parent checkpoint unchanged.

At the root, PUCT uses `Q / (Q + max(V, 128 + S / 12))` for exploitation.
V is the root's predicted remaining discounted gain in points. Selection
below the root and discounted backups retain the V8 rules. The actor
starts with 256 simulations, 10% root prior noise, the existing sampling rule
for the first 24 moves and unsharpened visit fractions as targets.
Training and zero-search validation use the V8 schedule.

### Tiered self-play

The optional `endgame` schedule in `run/settings.json` applies to new
decisions from `after_generation + 1`. The original `actor.json` pins the
base search. Use the commit in the updated settings for `trainer.revision`
when restoring. Without the schedule, V9 stays at 256 throughout.

| Largest tile before the move | Total simulations |
| --- | ---: |
| Up to 1,536 | 256 |
| 3,072 | 384 |
| 6,144 | 512 |

Each extension compacts the current trees and continues for another 128
visits with the original noise and per-game keys. Each GPU batch holds up
to 4,608 or 2,304 trees respectively. Overflow runs in additional batches.
Labels use the final visit fractions. A deal already in flight retains
its earlier targets. The next decision uses the new schedule immediately.

`search_counts` and `mean_simulations` cover all newly searched decisions
in the collection interval, excluding padding. Scores cover completed
training games, which may span the switch. Fixed-budget benchmark commands
and validation keep their explicit simulation counts.

### V9 discount by largest tile

The optional `discount_schedule` in `run/settings.json` records the last
constant-discount checkpoint in `after_generation`. The base actor and
its metadata stay pinned. The schedule applies to every newly searched
move in the next collection and every value target in the next fit.
An existing V9 run without a schedule keeps its constant 0.995 discount.

| Largest tile before this swipe | Discount on future gain |
| --- | ---: |
| Below 3,072 | 0.995 |
| 3,072 | 0.998 |
| 6,144 | 1.000 |

Each simulated edge backs up the immediate points gained plus the
parent board's discount times the continuation. A threshold-crossing
merge changes the discount starting with the following swipe. Compacted
trees retain the discount of each node. Exploration, visit targets,
score normalization, optimizer and zero-search validation are unchanged.

The trainer verifies archived returns using their original rule, then
recomputes column 33 in memory for older replay still in the window.
Fixed and recent holdouts use the same rule as training. New replay files
contain the new returns for entire games, including queued games and moves
before the switch. Original policy visits stay intact. Compare gameplay
across this boundary. Value loss uses different labels on each side.
The first new self-play group uses the last pre-switch weights and can
include moves from earlier generations.

#### Live V9 switch

| Checkpoint | Configuration |
| --- | --- |
| Gen 93 | Final constant 0.995 checkpoint, revision `fc8772b`, optimizer step 1,500,000 |
| Gen 94 | First collection and fit with scheduled discounts, revision `2bf9e0c` |

The reload restored 8,192 active games and 25 queued games. The Gen 93
replay window covers groups 74–93. The first scheduled fit rotates in
group 94, sampling groups 75–94. The zero-search mean at the switch was
482,792 over 2,048 fixed deals, with 104 wins. Gen 94 validation is the
first evaluation of weights updated with the new labels.

### Pinned rollback

Save the original settings separately before switching. At the boundary
record the SHA-256 of the server checkpoint's `hashes.json`. Once the Mac
backup verifies that full generation, run [pin_v9.py](pin_v9.py) before
the backup agent retires that actor stream. Supply the backup root, saved
original settings file, boundary generation, new destination directory
and server manifest digest in that order. Use Python 3.11 or later.

The snapshot includes checksums, the original trainer source archive
and revision, a full checkpoint, prior metrics and manifests, the active
replay window, and V1 source groups. Its stream includes lane IDs, boards,
counters, turns, unfinished trajectories, queued episodes and the next
deal ID. The preserved seeds, IDs, turns and update numbers determine
the random keys.

For rollback, pause the experimental worker at a completed checkpoint
and preserve that branch separately. In a **fresh** working copy of the
rollback directory verify `sha256sum -c SHA256SUMS`. Extract
`swipe-line-v9/trainer.tar.gz` inside `swipe-line-v9`. Provide the
matching `threes-lab/.venv` alongside the two run directories and zstd
on PATH. Run the archived V9 launcher from the restored directory. Keep
later generation directories out of this copy because recovery scans
ahead. Use a separate backup destination for the resumed timeline and
retarget monitoring so a newer backup acknowledgement cannot suppress
transfers. Verify the restored step, active lanes and first new generation.

### Monitoring and recovery

The [dashboard](http://127.0.0.1:8769/) uses `--swipe-v9`. Scaled target
shares count individual moves, excluding each game's V8 prefix and all
holdouts. The correction panel compares pre-fit and post-fit greedy EMA
moves on up to 16,384 held-out positions collected with the pre-fit EMA.
It excludes tied visit leaders from agreement statistics. The teacher
includes exploration noise. Agreement alone cannot establish move quality.
Gain calibration uses realized discounted points on the same sample.

The Mac backup agent uses `~/Threes-Backups/swipe-line-v9` and the
original V1 source. For restoration, keep `trainer.revision`, V9 run
metadata, Gen 0–12 history including the Gen 12 manifest, all generation
metrics and manifests, and Gen 13's `prefixes.json` after that checkpoint
publishes. Restore the latest full checkpoint with the actor stream,
the 20 most recent replay groups with episode files, and V1 Gen 134–163.
Use `run/STOP` for a stop after the next checkpoint.
