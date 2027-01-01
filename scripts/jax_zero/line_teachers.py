"""Matched search labels on archived Gen 12 boards, independent of the students."""

import fcntl
from functools import partial
from pathlib import Path

import jax
import numpy as np

from . import (
    efficiency,
    game,
    line_actor,
    line_benchmark,
    line_boost_trial,
    line_label_trial,
    line_noise,
    root_trial,
    search,
    v1,
)
from . import line_distill_data as data
from .line_capacity_trial import OUT, ROOT, SOURCE, progress

METHODS = ("baseline", "scaled", "halving")
PANELS = {
    "held": data.EVAL_SEED,
    **{f"teacher-{i}": data.train_seed(i) for i in range(1, data.ROUNDS + 1)},
}
BATCH = data.SEARCH_BATCH
MANIFEST = OUT / "labels.json"


def load(tag):
    """Check the checkpoint, deal range, file contents and unique position IDs."""
    rows, ids = line_boost_trial.panel(SOURCE, tag, PANELS[tag])
    with np.load(SOURCE / f"{tag}.npz") as f:
        turns = f["turns"]
    n = data.HELD if tag == "held" else data.ROWS
    if len(rows) != n or turns.shape != (n,) or (turns < 0).any():
        raise ValueError("bad archived positions")
    if len(np.unique((ids.astype("i8") << 32) + turns)) != n:
        raise ValueError("repeated board ID")
    return rows, ids, turns


@partial(jax.jit, static_argnames=("method", "simulations"))
def label(net, states, ids, method, simulations=data.SIMS):
    keys = line_label_trial.replay_keys(ids, states.moves)
    if method == "baseline":
        result = search.search(
            net, states, keys, simulations, game.GAIN_DISCOUNT, False
        )
    elif method in METHODS:
        result = root_trial.run(net, states, keys, simulations, method=method)
    else:
        raise ValueError(method)
    # Halving visits reflect its allocation, not the final move ranking.
    return result.observation, result.policy, result.action


def validate(rows, q, moves, method):
    if q.shape != (len(rows), 4) or moves.shape != (len(rows),):
        raise ValueError("bad label shapes")
    if not np.isfinite(q).all() or (q < 0).any() or np.any(q[rows[:, 22:26] < 0]):
        raise ValueError("invalid policy")
    np.testing.assert_allclose(q.sum(1), 1, atol=2e-6, rtol=0)
    if (moves < 0).any() or (moves >= 4).any():
        raise ValueError("invalid move")
    np.testing.assert_array_equal(q[np.arange(len(q)), moves], q.max(1))
    if method == "halving":
        if np.any((q > 0).sum(1) > 2):
            raise ValueError("more than two finalists")
    else:
        np.testing.assert_array_equal(q * data.SIMS, np.rint(q * data.SIMS))
    if method == "baseline":
        np.testing.assert_array_equal(q, rows[:, 26:30])


def spec():
    return {
        "revision": Path("study.revision").read_text().strip(),
        "checkpoint": data.TEACHER,
        "panels": {tag: v1.read(SOURCE / f"{tag}.json")["sha256"] for tag in PANELS},
        "methods": list(METHODS),
        "simulations": data.SIMS,
        "discount": game.GAIN_DISCOUNT,
        "batch": BATCH,
        "jax": jax.__version__,
        "exploration": False,
    }


def make():
    line_noise.guard()
    if jax.default_backend() != "gpu":
        raise RuntimeError("expected GPU")
    cfg = data.verify_teacher(ROOT)
    net = line_actor.model(line_benchmark.load_actor(ROOT, 12, cfg), 6)
    settings = spec()
    report = (
        v1.read(MANIFEST)
        if MANIFEST.exists()
        else {"settings": settings, "files": {}, "complete": False}
    )
    if settings != report["settings"]:
        raise ValueError("changed label settings")
    v1.save(MANIFEST, report)
    for tag in PANELS:
        line_noise.guard()
        rows, ids, turns = load(tag)
        n = data.GAMES
        progress("Verifying archived PUCT", panel=tag, positions=n)
        state = efficiency.decode(rows[:n], turns[:n])
        obs, q, moves = jax.device_get(label(net, state, ids[:n], "baseline"))
        np.testing.assert_allclose(obs, rows[:n, :26], atol=1e-6)
        validate(rows[:n], q, moves, "baseline")
        for method in METHODS[1:]:
            path = OUT / f"{tag}-{method}.npy"
            if path.name in report["files"]:
                if v1.digest(path) != report["files"][path.name]["sha256"]:
                    raise ValueError(f"corrupt labels in {path}")
                continue
            targets = np.empty((len(rows), 4), "f")
            for start in range(0, len(rows), BATCH):
                line_noise.guard()
                sl = slice(start, start + BATCH)
                state = efficiency.decode(rows[sl], turns[sl])
                obs, q, moves = jax.device_get(label(net, state, ids[sl], method))
                np.testing.assert_allclose(obs, rows[sl, :26], atol=1e-6)
                validate(rows[sl], q, moves, method)
                targets[sl] = q
                if start % (8 * BATCH) == 0 or start + BATCH >= len(rows):
                    progress(
                        "Generating labels",
                        teacher=method,
                        panel=tag,
                        done=start + len(q),
                        total=len(rows),
                        files=len(report["files"]),
                    )
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, targets)
            tmp.replace(path)
            report["files"][path.name] = {
                "sha256": v1.digest(path),
                "count": len(rows),
                "mean_max": float(targets.max(1).mean()),
                "entropy": float(
                    -(targets * np.log(np.maximum(targets, 1e-30))).sum(1).mean()
                ),
            }
            v1.save(MANIFEST, report)
    report["complete"] = True
    v1.save(MANIFEST, report)
    progress("Labels ready", files=len(report["files"]))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        make()
