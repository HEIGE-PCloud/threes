"""Short equal-time policy reanalysis pilot, isolated from online self-play.

Each arm starts at the same weights, EMA, and Adam age. Re-search a shuffled
prefix of the training games, replacing only visit distributions. The rest of
the replay and all realized value targets are unchanged. This screens for a
regression when learning from the new targets, not changes in the distribution
of future self-play games. Timings use synchronized wall time on the same GPU.
"""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import attention, budget, efficiency, scale_trial, v1_eval, v1_metrics


def paired(a, b):
    if not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError("unmatched game IDs")
    delta = a[:, 2] - b[:, 2]
    radius = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
    return [
        float(delta.mean()),
        float(delta.mean() - radius),
        float(delta.mean() + radius),
    ]


def play(w, n, seed):
    return v1_eval.play(attention.mixed(w), 0, n, lambda *_: None, seed=seed)


def reanalyse(a, w, rows, turns):
    idx = np.random.default_rng(a.seed).permutation(len(rows))
    n = a.batch
    methods = {}
    for name in a.variants:
        impl, _, tree = name.partition("/")
        fn = jax.jit(efficiency.policy(tree or "baseline", 256, True))
        methods[name] = fn, efficiency.model(w, impl)

    def inputs(start):
        ix = idx[start : start + n]
        if len(ix) != n:
            raise ValueError("replay exhausted, use a shorter pilot")
        return jax.block_until_ready(
            (
                jax.device_put(efficiency.decode(rows[ix], turns[ix])),
                jax.random.split(jax.random.key(a.seed + start), n),
            )
        )

    warm = inputs(0)
    stats = {}
    for name, (fn, weights) in methods.items():
        jax.block_until_ready(fn(weights, *warm))
        stats[name] = {"search_seconds": 0.0, "positions": 0, "policies": []}
        print("warmed", name)
    # Interleave equal-sized batches while both arms have time remaining.
    # Stop the search portion after a whole batch and debit its actual time.
    while True:
        active = False
        for name, (fn, weights) in methods.items():
            item = stats[name]
            if item["search_seconds"] >= a.seconds * a.search_fraction:
                continue
            active = True
            st, keys = inputs(item["positions"])
            start = time.perf_counter()
            result, _ = fn(weights, st, keys)
            item["policies"].append(np.asarray(result.policy))
            item["search_seconds"] += time.perf_counter() - start
            item["positions"] += n
        if not active:
            break
    for name, item in stats.items():
        print(name, item["positions"], item["search_seconds"])
    return stats, idx


def run(a):
    initial = trial.restore(
        a.folder / "state.npz", scale_trial.initial(trial.init(v1_eval.NAME, 402))
    )
    w = attention.mixed(initial[3])
    rows, turns = efficiency.replay(a.folder, held=False)
    held, _ = efficiency.replay(a.folder)
    valid = v1_metrics.sample(held, 16384, a.seed)
    stats, idx = reanalyse(a, w, rows, turns)
    boards, other = budget.pack([rows], len(rows))
    boards = jax.device_put(boards)
    key = jax.random.key(a.seed)

    def train(state, x):
        return jax.block_until_ready(
            scale_trial.block(
                state, boards, x, key, steps=a.block, bf16=True, online=True
            )
        )

    # The warmup is discarded, including updated moments.
    train(initial, jax.device_put(other))
    arms = {}
    for name, item in stats.items():
        modified = other.copy()
        modified[idx[: item["positions"]], 10:14] = np.concatenate(item.pop("policies"))
        item.update(training_seconds=0.0, updates=0)
        arms[name] = initial, jax.block_until_ready(jax.device_put(modified))
    while True:
        active = False
        for name, item in stats.items():
            if item["search_seconds"] + item["training_seconds"] >= a.seconds:
                continue
            active = True
            state, x = arms[name]
            start = time.perf_counter()
            state, loss = train(state, x)
            item["training_seconds"] += time.perf_counter() - start
            item["updates"] += a.block
            arms[name] = state, x
            if not np.isfinite(np.asarray(loss)).all():
                raise FloatingPointError("nonfinite statistics")
        if not active:
            break
    if any(x["updates"] == 0 for x in stats.values()):
        raise ValueError("time budget too short for one training block")
    models = {"initial": initial[3]} | {
        name: state[3] for name, (state, _) in arms.items()
    }
    output = {}
    panels = {}
    for name, weights in models.items():
        games = play(weights, a.games, a.game_seed)
        panels[name] = games
        output[name] = stats.get(name, {}) | {
            "loss": v1_metrics.losses(weights, valid),
            "validation": v1_eval.summary(games),
            "score_delta_vs_initial": paired(games, panels["initial"]),
        }
        print(name, output[name]["validation"]["mean_score"])
    for name, panel in panels.items():
        output[name]["score_delta_vs_baseline"] = paired(panel, panels["baseline"])
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--variants", nargs="+", default=["baseline", "baseline/adaptive"])
    p.add_argument("--seconds", type=float, default=35)
    p.add_argument("--search-fraction", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--seed", type=int, default=72653)
    p.add_argument("--game-seed", type=int, default=722000000)
    a = p.parse_args()
    if (
        not 0 < a.search_fraction < 1
        or min(a.seconds, a.batch, a.block) <= 0
        or a.games < 2
    ):
        p.error("invalid budget")
    if (
        "baseline" not in a.variants
        or "initial" in a.variants
        or len(set(a.variants)) != len(a.variants)
    ):
        p.error("include baseline and use unique arm names")
    if jax.default_backend() != "gpu":
        raise RuntimeError("requires GPU")
    info = dict(
        vars(a),
        folder=a.folder.name,
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
    )
    del info["output"]
    data = run(a)
    with a.output.open("x") as f:
        json.dump({"settings": info, "results": data}, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
