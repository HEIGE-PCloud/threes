"""Online Swipe-Line V1. Commit one complete generation at a time."""

import argparse
import fcntl
import shutil
import time
from pathlib import Path

import jax
import numpy as np

from . import game, line_actor, line_bootstrap, line_model, line_progress, v1
from . import scale_trial as scale
from . import v1_metrics as metrics
from . import v1_stream as streams

MANIFEST = "e0cda21b1b8104166d24ce7760863ed983abf74e8e3377a8c8c19a8dc71b2d45"
AGE = 96000
WEIGHT = 0.25
LR_SCALE = 8.0
MODEL_SEED = 157
PLAY_SEED = 1501000000
FIT_SEED = 61003001
# Keep JAX shapes stable as the mixed replay window grows.
MIN_ROWS = 16 * 4194304


def settings(commit):
    return {
        "architecture": "swipe-line-v1",
        "parameters": 268251,
        "discount": 0.995,
        "score_weight": WEIGHT,
        "actor": line_actor.settings("baseline"),
        "simulations": v1.SIMULATIONS,
        "games": v1.GAMES,
        "extra": v1.HOLD,
        "steps": v1.UPDATES,
        "seed": PLAY_SEED,
        "model_seed": MODEL_SEED,
        "fit_seed": FIT_SEED,
        "split_seed": v1.SEED,
        "batch": v1.BATCH,
        "train_batch": scale.BATCH,
        "validation_games": 2048,
        "validation_simulations": 0,
        "validation_seed": v1.ev.SEED,
        "continuous": True,
        "forever": True,
        "window": v1.WINDOW,
        "precision": "BF16",
        "ema": scale.EMA,
        "initial_age": AGE,
        "online_lr_scale": LR_SCALE,
        "manifest_sha256": MANIFEST,
        "commit": commit,
        "jax": jax.__version__,
    }


def check_gain(rows, *, tiered=False):
    """Check every stored return, including the final insertion and episode cuts."""
    if not len(rows) or rows[-1, 31] != 1:
        raise ValueError("incomplete discounted replay")
    # Bounded blocks include a one-row lookahead across nonterminal boundaries.
    for i in range(0, len(rows), 65536):
        block = rows[i : i + 65536]
        following = rows[i : i + len(block) + 1]
        points = game.POINTS[following[:, :16].astype("u1")].sum(1, dtype=np.int32)
        nxt = np.roll(points, -1)[: len(block)]
        future = np.roll(following[:, 33], -1)[: len(block)]
        end = block[:, 31] == 1
        predicted = np.where(end, block[:, 32], nxt) - points[: len(block)]
        factor = (
            game.tiered_discount(block[:, :16], np)
            if tiered
            else np.float32(game.GAIN_DISCOUNT)
        )
        predicted = predicted.astype("f") + np.where(end, 0, future) * factor
        if not np.array_equal(predicted, block[:, 33]):
            raise ValueError("incorrect discounted gain in replay")


def check_group(path, g, train, held, seen, seed=PLAY_SEED, *, games=None, extra=None):
    episodes = np.load(path / "episodes.npy", allow_pickle=False)
    line_bootstrap.describe(
        episodes,
        g,
        seen,
        v1.GAMES if games is None else games,
        v1.HOLD if extra is None else extra,
    )
    if np.any(episodes[:, 0] < seed):
        raise ValueError("wrong online seed range")
    for i, rows in enumerate((train, held)):
        line_bootstrap.check_rows(rows, episodes[episodes[:, 6] == i])


def window(root, source, g):
    """Reconstruct the exact training order. Never train on either holdout."""
    (boards, other), edges, fixed = line_bootstrap.load(source)
    pools, recent = [], []
    for i in range(49 + g, 69):
        ix = slice(edges[i], edges[i + 1])
        pools.append(np.concatenate([boards[ix], other[ix]], axis=1))
    del boards, other
    seen = set()
    for i in range(max(1, g - v1.WINDOW + 1), g + 1):
        path = v1.folder(root, i)
        hashes = v1.read(path / "hashes.json")
        for name in line_bootstrap.FILES:
            if v1.digest(path / name) != hashes[name]:
                raise ValueError(f"corrupt replay {i} {name}")
        with streams.compressed(path / "replay.zst", False) as f:
            train, held = streams.get(f), streams.get(f)
        check_group(path, i, train, held, seen)
        pools.append(train)
        recent.append(held)
    if len(pools) != v1.WINDOW:
        raise ValueError("incomplete replay")
    return pools, recent, metrics.sample(fixed, metrics.SIZE, 398)


def restore(root):
    template = scale.initial(line_model.initialize(MODEL_SEED))
    if sum(x.size for x in jax.tree.leaves(template[0])) != 268251:
        raise ValueError("architecture changed")
    if v1.folder(root, 0).exists():
        progress, state, stream = v1.load_checkpoint(root, template, AGE)
        if len(stream.stream.ids) != v1.BATCH or int(stream.stream.next_id) != (
            PLAY_SEED
            + v1.BATCH
            + progress["latest"] * (v1.GAMES + v1.HOLD)
            + len(stream.ready)
        ):
            raise ValueError("actor boundary mismatch")
        return progress, state, stream
    if (root / "progress.json").exists():
        raise ValueError("missing initial checkpoint")
    return {}, template, streams.Games(PLAY_SEED, v1.BATCH)


def prune(root, g, *, replay_keep=30):
    """Never retire a file until a recoverable copy has reached the Mac."""
    ack = root / "backup.json"
    if not ack.exists():
        return
    full = v1.read(ack)["full"]
    if not 0 <= full <= g:
        raise ValueError("invalid backup acknowledgement")
    marker = root / "retention.json"
    previous = v1.read(marker) if marker.exists() else {}
    retained = {}
    for name, keep in (
        ("stream.zst", 3),
        ("replay.zst", replay_keep),
        ("state.npz", 100),
    ):
        through = min(full - 1, g - keep)
        for i in range(previous.get(name, 0) + 1, through + 1):
            (v1.folder(root, i) / name).unlink(missing_ok=True)
        retained[name] = max(through, 0)
    v1.save(marker, retained)


def run(root, source, commit):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    if v1.digest(source / "manifest.json") != MANIFEST:
        raise ValueError("expected verified Transformer Gen 49–68 replay")
    cfg = root / "settings.json"
    config = settings(commit)
    if cfg.exists() and v1.read(cfg) != config:
        raise ValueError("settings mismatch")
    v1.save(cfg, config)
    line_actor.prepare(root, variant="base")
    progress, state, stream = restore(root)
    latest = progress.get("latest", -1)
    g = latest + 1
    v1.live(root, g, "Verifying replay")
    pools, hold, fixed = window(root, source, max(latest, 0))
    train(root, config, progress, state, stream, pools, hold, fixed)


def train(root, config, progress, state, stream, pools, hold, fixed, minimum=MIN_ROWS):
    g = progress.get("latest", -1) + 1
    window_size = config["window"]
    if len(pools) != window_size:
        raise ValueError("incomplete replay")
    print(
        "Verified replay",
        sum(map(len, pools)),
        "positions. Next generation",
        g,
        flush=True,
    )
    while not (root / "STOP").exists():
        if g:
            prune(root, g - 1, replay_keep=config.get("replay_keep", 30))
        if shutil.disk_usage(root).free < 2 * 1024**3:
            raise OSError("less than 2 GiB free")
        out = v1.stage(root)
        row = {
            "generation": g,
            "started": time.time(),
            "updates": config["steps"] if g else config["initial_age"],
        }
        recent = correction_probe = None
        if g:
            if "scaled_after" in config:
                starts = line_progress.prefixes(stream)
            v1.live(root, g, "Starting self-play")
            schedule = config.get("discount_schedule")
            tiered = schedule is not None and g > schedule["after_generation"]
            if tiered:
                row["discount_schedule"] = schedule
            current, rows, unseen = line_actor.collect(
                root,
                g,
                stream,
                state[3],
                out,
                passes=config["actor"]["passes"],
                train_games=config["games"],
                held_games=config["extra"],
                endgame="endgame" in config
                and g > config["endgame"]["after_generation"],
                tiered_discount=tiered,
            )
            check_group(
                out,
                g,
                rows,
                unseen,
                set(),
                config["seed"],
                games=config["games"],
                extra=config["extra"],
            )
            if config.get("model", {}).get("discounted_gain"):
                check_gain(rows, tiered=tiered)
                check_gain(unseen, tiered=tiered)
            pools = (pools + [rows])[-window_size:]
            hold = (hold + [unseen])[-window_size:]
            recent = metrics.sample(np.concatenate(hold), metrics.SIZE, v1.SEED + g)
            row["self_play"] = current
            if "scaled_after" in config:
                stats, fresh = line_progress.record(
                    root, out, g, config["scaled_after"], window_size, starts, pools
                )
                row.update(stats)
                correction_probe = line_progress.prepare(
                    state[3], unseen, fresh, config["seed"] + g
                )
        state, curve, probe, count, elapsed = v1.fit(
            root,
            g,
            state,
            pools,
            fixed,
            initial_age=config["initial_age"],
            score_weight=config["score_weight"],
            lr_scale=config["online_lr_scale"],
            seed=config["fit_seed"],
            minimum=minimum,
            steps=config["steps"],
            switch_after=config.get("switch_after", 0),
        )
        if correction_probe is not None:
            row["corrections"] = line_progress.finish(state[3], correction_probe)
        diag, validation = v1.validate(
            root,
            g,
            state,
            probe,
            fixed,
            recent,
            None,
            out,
            score_weight=config["score_weight"],
        )
        row.update(
            validation=validation,
            diagnostics=diag,
            curve=curve,
            training_seconds=elapsed,
            learning_rate=curve[-1]["lr"],
            last_loss=curve[-1]["loss"],
            replay_rows=count,
            online_fraction=sum(map(len, pools[max(0, window_size - g) :])) / count,
        )
        v1.checkpoint(root, g, out, state, stream, row, progress)
        g += 1
    v1.live(root, g - 1, "Stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args.run, args.source, args.commit)
        except BaseException as exc:
            v1.save(args.run / "failure.json", {"error": str(exc), "time": time.time()})
            raise
