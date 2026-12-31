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
