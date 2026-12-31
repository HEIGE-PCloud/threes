"""Swipe-Line V3. Complete a frozen cohort, train twice, keep no replay."""

import argparse
import fcntl
import math
import shutil
import time
from pathlib import Path

import jax
import numpy as np
from jax import lax

from . import architecture_trial as trial
from . import (
    line_actor,
    line_bootstrap,
    line_million,
    line_model,
    line_online,
    line_train,
    rollout,
    v1,
)
from . import scale_trial as scale
from . import v1_metrics as metrics

GAMES = 4096
EPOCHS = 2
WIDTHS = (4096, 2048, 1024, 512, 128)
CHUNK = 8
BLOCK = 250


def settings(commit):
    cfg = line_online.settings(commit)
    del cfg["split_seed"], cfg["steps"]
    return cfg | {
        "architecture": "swipe-line-v3",
        "games": GAMES,
        "extra": 0,
        "batch": GAMES,
        "continuous": False,
        "window": 0,
        "epochs": EPOCHS,
        "actor": cfg["actor"] | {"batch": GAMES, "widths": list(WIDTHS)},
    }


@jax.jit
def subset(stream, indices):
    return rollout.Stream(
        stream.ids[indices],
        jax.tree.map(lambda a: a[indices], stream.states),
        stream.next_id,
    )


@jax.jit
def play_chunk(stream, model):
    def step(s, _):
        return rollout.advance(s, model, v1.SIMULATIONS, 0.995, True, refill=False)

    return lax.scan(step, stream, None, length=CHUNK)


def collect(root, g, model, out):
    """Preserve original lane IDs across compactions. Only count real moves."""
    seed = line_online.SEED + (g - 1) * GAMES
    if seed + GAMES >= 2**32:
        raise OverflowError("deal id range exhausted")
    started = time.monotonic()
    v1.live(root, g, "Starting self-play")
    stream = rollout.start(np.uint32(seed), GAMES)
    lanes = np.arange(GAMES)
    parts = [[] for _ in range(GAMES)]
    games = np.zeros((GAMES, 7), dtype=np.int64)
    games[:, 0] = seed + lanes
    games[:, 4:6] = g - 1
    tick = work = moves = 0
    crowded = GAMES
    alive = GAMES
    while alive:
        stream, events = play_chunk(stream, model)
        events = jax.device_get(events)
        work += len(lanes) * CHUNK
        live = np.flatnonzero(lanes >= 0)
        if not np.array_equal(events.ids[0, live], games[lanes[live], 0]):
            raise ValueError("deal changed during self-play")
        ended = events.done.any(axis=0)
        lengths = np.where(ended, events.done.argmax(axis=0) + 1, CHUNK)
        moves += int(lengths[live].sum())
        for j in live:
            slot, size = lanes[j], lengths[j]
            parts[slot].append(rollout.Step(*(a[:size, j] for a in events)))
            if ended[j]:
                games[slot, 1:4] = (
                    tick + size,
                    events.points[size - 1, j],
                    events.rank[size - 1, j],
                )
                lanes[j] = -1
        if tick <= 50 < tick + CHUNK:
            # Row 50 is the position after 50 moves. Include games already lost.
            crowded = (
                GAMES
                - len(live)
                + int(
                    np.count_nonzero(
                        ((events.rows[50 - tick, live, :16] == 0).sum(1) <= 1)
                        | (lengths[live] <= 50 - tick)
                    )
                )
            )
        tick += CHUNK
        keep = np.flatnonzero(lanes >= 0)
        alive = len(keep)
        if alive:
            width = min(w for w in WIDTHS if w >= alive)
            if width < len(lanes):
                # Padded copies are never logged or counted as active games.
                stream = subset(stream, np.resize(keep, width).astype("i"))
                lanes = np.pad(lanes[keep], (0, width - alive), constant_values=-1)
        elapsed = time.monotonic() - started
        v1.live(
            root,
            g,
            "Self-play",
            done=GAMES - alive,
            total=GAMES,
            tick=tick,
            seconds=elapsed,
            decisions=moves,
            width=len(lanes),
            early=int(((games[:, 1] > 0) & (games[:, 1] < 200)).sum())
            if tick >= 200
            else None,
            crowded=crowded if tick > 50 else None,
            rate=moves / elapsed,
        )
    line_bootstrap.describe(games, g, set(), GAMES, 0)
    if moves != games[:, 1].sum():
        raise ValueError("missing moves")
    v1.live(root, g, "Building training targets")
    rows = np.empty((moves, 34), dtype="f")
    offset = 0
    for game, length in zip(parts, games[:, 1], strict=True):
        rows[offset : offset + length] = rollout.finish(game, 0.995)
        offset += length
        game.clear()
    line_bootstrap.check_rows(rows, games)
    np.save(out / "episodes.npy", games)
    seconds = time.monotonic() - started
    stats = v1.ev.summary(games[:, :4]) | {
        "seconds": seconds,
        "simulations": v1.SIMULATIONS,
        "discount": 0.995,
        "decisions": moves,
        "crowded": crowded,
        "padded_decisions": work - moves,
        "decisions_per_second": moves / seconds,
        "first_version": g - 1,
        "last_version": g - 1,
        "mixed_games": 0,
        "held_out": 0,
    }
    print("self-play", g, stats, flush=True)
    return stats, rows


def epoch_order(count, batch, seed):
    """One permutation. Spread padding across batches to avoid tiny updates."""
    if count <= 0 or batch <= 0:
        raise ValueError("empty epoch")
    steps = math.ceil(count / batch)
    order = np.full((steps, batch), -1, dtype=np.int32)
    size, extra = divmod(count, steps)
    values = np.arange(count, dtype=np.int32)
    np.random.default_rng(seed).shuffle(values)
    end = (size + 1) * extra
    if extra:
        order[:extra, : size + 1] = values[:end].reshape(extra, size + 1)
    order[extra:, :size] = values[end:].reshape(steps - extra, size)
    return order


def fit(root, g, state, rows, fixed):
    start = time.monotonic()
    v1.live(root, g, "Shuffling fresh positions")
    count, probe, inputs = v1.packed([rows], minimum=2 * 4194304)
    batch = scale.BATCH
    total = EPOCHS * math.ceil(count / batch)
    stats = np.empty((total, 3), dtype="f")
    age = int(state[-1])
    curve = []
    done = 0
    for epoch in range(EPOCHS):
        order = epoch_order(count, batch, [line_online.FIT_SEED, g, epoch])
        for i in range(0, len(order), BLOCK):
            indices = order[i : i + BLOCK]
            num = len(indices)
            indices = np.pad(indices, ((0, BLOCK - num), (0, 0)), constant_values=-1)
            state, block = scale.block(
                state,
                *inputs,
                jax.random.key(line_online.FIT_SEED),
                batch=batch,
                steps=BLOCK,
                bf16=True,
                online=True,
                indices=indices,
                score_weight=line_train.WEIGHT,
                initial_age=line_online.AGE,
                lr_scale=4.0,
            )
            stats[done : done + num] = np.asarray(block)[:num]
            done += num
            if (
                not np.isfinite(stats[done - num : done]).all()
                or int(state[-1]) != age + done
            ):
                raise FloatingPointError("invalid training step")
            recent = stats[max(0, done - 1000) : done]
            curve.append(
                {
                    "updates": done,
                    "epoch": epoch + 1,
                    "loss": float(recent[:, 0].mean()),
                    "norm": float(recent[:, 1].mean()),
                    "clipped": float((recent[:, 1] > 1).mean()),
                    "lr": float(recent[-1, 2]),
                    "fixed": metrics.losses(state[3], fixed[:8192], line_train.WEIGHT)[
                        "total"
                    ],
                }
            )
            v1.live(
                root,
                g,
                "Training",
                epoch=epoch + 1,
                done=done,
                total=total,
                seconds=time.monotonic() - start,
                curve=curve,
            )
        print("epoch", g, epoch + 1, curve[-1], flush=True)
    return state, probe, curve, time.monotonic() - start


def restore(root, initial):
    template = scale.initial(
        line_model.initialize(line_million.SEED, **line_online.MODEL)
    )
    if not v1.folder(root, 0).exists():
        if (root / "progress.json").exists() or v1.digest(
            initial
        ) != line_online.CHECKSUM:
            raise ValueError("missing checkpoint or wrong initialization")
        state = trial.restore(initial, template)
        if int(state[-1]) != line_online.AGE:
            raise ValueError("wrong optimizer age")
        return {}, state
    g = (
        v1.read(root / "progress.json")["latest"]
        if (root / "progress.json").exists()
        else 0
    )
    while v1.folder(root, g + 1).exists():
        g += 1
    folder = v1.folder(root, g)
    for name, expected in v1.read(folder / "hashes.json").items():
        if v1.digest(folder / name) != expected:
            raise ValueError(f"corrupt checkpoint {g} {name}")
    state = trial.restore(folder / "state.npz", template)
    progress = v1.read(folder / "progress.json")
    prev = (
        v1.read(v1.folder(root, g - 1) / "progress.json")
        if g
        else {"steps": line_online.AGE, "positions": 0}
    )
    expected = EPOCHS * math.ceil(
        (progress["positions"] - prev["positions"]) / scale.BATCH
    )
    if (
        progress["latest"] != g
        or progress["games"] != g * GAMES
        or progress["steps"] != prev["steps"] + expected
        or int(state[-1]) != progress["steps"]
    ):
        raise ValueError("incorrect generation or optimizer age")
    v1.save(root / "progress.json", progress)
    return progress, state


def run(root, source, initial, commit):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    config = settings(commit)
    for name, content in [("settings.json", config), ("actor.json", config["actor"])]:
        path = root / name
        if path.exists() and v1.read(path) != content:
            raise ValueError(f"incompatible {name}")
        v1.save(path, content)
    progress, state = restore(root, initial)
    zero = v1.folder(root, 0)
    if progress:
        if v1.digest(zero / "fixed.npy") != v1.read(zero / "hashes.json")["fixed.npy"]:
            raise ValueError("corrupt fixed validation probe")
        fixed = np.load(zero / "fixed.npy", allow_pickle=False)
    else:
        v1.live(root, 0, "Preparing held-out validation")
        # Match V2's diagnostic sample. No bootstrap data enters the optimizer.
        held = line_million.groups(source, lambda *a, **kw: None)[1]
        fixed = metrics.sample(np.concatenate(held), metrics.SIZE, line_million.SEED)
        del held
    g = progress.get("latest", -1) + 1
    while not (root / "STOP").exists():
        if shutil.disk_usage(root).free < 2 * 1024**3:
            raise OSError("less than 2 GiB free")
        out = v1.stage(root)
        row = {
            "generation": g,
            "started": time.time(),
            "updates": 0,
            "training_seconds": 0.0,
            "last_loss": None,
            "curve": [],
            "epochs": 0,
            "learning_rate": float(scale.online_rate(state[-1], line_online.AGE) * 4),
        }
        if g:
            stats, rows = collect(
                root, g, line_actor.model(state[3], line_online.MODEL["depth"]), out
            )
            before = state[3]
            state, probe, curve, seconds = fit(root, g, state, rows, fixed)
            row.update(
                self_play=stats,
                epochs=EPOCHS,
                updates=curve[-1]["updates"],
                curve=curve,
                training_seconds=seconds,
                learning_rate=curve[-1]["lr"],
                last_loss=curve[-1]["loss"],
            )
            del rows
            row["before"] = metrics.losses(before, probe, line_train.WEIGHT)
            del before
        else:
            np.save(out / "fixed.npy", fixed)
            probe = fixed
        diag, validation = v1.validate(
            root,
            g,
            state,
            probe,
            fixed,
            None,
            None,
            out,
            score_weight=line_train.WEIGHT,
        )
        if g:
            diag["fresh"] = metrics.diagnostics(
                line_model.mixed(state[3]), probe[:16384]
            )
        del probe
        if not g:
            diag.pop("train")
            diag.pop("gap")
        row.update(diagnostics=diag, validation=validation)
        v1.checkpoint(root, g, out, state, None, row, progress)
        g += 1
    v1.live(root, g - 1, "Stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args.run, args.source, args.initial, args.commit)
        except Exception as exc:
            v1.save(args.run / "failure.json", {"time": time.time(), "error": str(exc)})
            raise
