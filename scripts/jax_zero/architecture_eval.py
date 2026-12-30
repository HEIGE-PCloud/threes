"""Paired zero-search games, fixed-board risk, and shared-GPU throughput."""

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from . import architecture_trial as trial
from . import game, network, rollout, search

PANELS = {"validation": (30000000, 512), "fresh": (473000000, 2048)}


def play(w, panels=None):
    ids = np.concatenate(
        [
            np.arange(seed, seed + n, dtype="uint32")
            for seed, n in (panels or PANELS).values()
        ]
    )
    # Padding games receive larger IDs than either scored panel.
    stream = rollout.Stream(
        jnp.asarray(ids),
        jax.jit(rollout.deal)(jnp.asarray(ids)),
        jnp.uint32(ids.max() + 1),
    )
    results = np.zeros((len(ids), 3), dtype="i")
    for t in range(0, 20000, 16):
        stream, events = rollout.chunk(stream, w, 0, 0.995, False, 16, True)
        done, points, ranks = jax.device_get((events.done, events.points, events.rank))
        mask = (results[:, 0] == 0) & done.any(0)
        lane = np.flatnonzero(mask)
        tick = done[:, lane].argmax(0)
        results[lane] = np.column_stack(
            [t + tick + 1, points[tick, lane], ranks[tick, lane]]
        )
        if (results[:, 0] > 0).all():
            return np.column_stack([ids, results])
    raise RuntimeError("unfinished deal")


def table(a):
    return {
        "games": len(a),
        "mean": float(a[:, 2].mean()),
        "median": float(np.median(a[:, 2])),
        "moves": float(a[:, 1].mean()),
        "under_200": int(sum(a[:, 1] < 200)),
        "reached": [int(sum(a[:, 3] >= i)) for i in range(12, 16)],
    }


def audit_data(source):
    p = dict(np.load(source / "positions.npz"))
    r = np.loadtxt(source / "risk.csv", delimiter=",")
    r = r[np.lexsort((r[:, 0], r[:, 1]))]
    if not np.array_equal(r[:, :2], np.c_[p["lane"], p["turn"]]):
        raise ValueError("risk mismatch")
    risk = r[:, 7:11]
    if not np.array_equal(risk >= 0, p["rows"][:, 22:26] == 0):
        raise ValueError("illegal actions")
    excess = np.maximum(0, risk - np.where(risk < 0, 2, risk).min(1)[:, None])
    return p, excess


def tactics(p, excess, acts):
    ix = np.arange(len(acts))
    if np.any(p["rows"][ix, 22 + acts] != 0):
        raise ValueError("illegal")
    risky = excess[ix, acts] >= 0.1 - 1.0e-8
    return {
        "moves": int(sum(risky)),
        "games": len(np.unique(p["lane"][risky])),
        "sum_excess": float(excess[ix, acts].sum()),
    }


predict = jax.jit(network.predict)


def greedy(w, p):
    xs = p["rows"]
    chunks = []
    for i in range(0, len(xs), 1024):
        policy, _ = predict(w, xs[i : i + 1024, :26])
        chunks.append(np.asarray(policy))
    priors = np.concatenate(chunks)
    if not np.isfinite(priors).all():
        raise FloatingPointError
    return 3 - priors[:, ::-1].argmax(1)


@jax.jit
def solve(w, x, turn, ids):
    s = game.State(
        x[:, :16].astype("i"),
        x[:, 16].astype("i") + 1,
        jnp.rint(x[:, 17:20] * 4).astype("i"),
        turn.astype("i"),
        jnp.rint(x[:, 21] * 21).astype("i"),
    )
    keys = jax.vmap(lambda i, t: random.split(random.fold_in(random.key(i), t + 1))[0])(
        ids, s.moves
    )
    return search.search(w, s, keys, 256, 0.995, False).action


def tactical_search(w, p, excess):
    # Skipping positions where every legal move is below the threshold
    # leaves the count of mistakes exactly unchanged.
    select = np.flatnonzero(excess.max(1) >= 0.10 - 1e-8)
    acts = []
    for start in range(0, len(select), 1024):
        ix = select[np.minimum(start + np.arange(1024), len(select) - 1)]
        acts.append(
            np.asarray(solve(w, p["rows"][ix, :26], p["turn"][ix], p["ids"][ix]))
        )
    subset = {k: v[select] for k, v in p.items() if k in ("rows", "lane")}
    summary = tactics(subset, excess[select], np.concatenate(acts)[: len(select)])
    del summary["sum_excess"]
    return dict(positions=len(select), **summary)


def throughput(models, p):
    rng = np.random.default_rng(992)
    result = {}
    for n in (1024, 8192):
        x = jax.device_put(p["rows"][:n, :26])
        for w in models.values():
            jax.block_until_ready(predict(w, x))
        times = {k: [] for k in models}
        for _ in range(9):
            for k in rng.permutation(list(models)):
                t = time.perf_counter()
                for _ in range(20):
                    v = predict(models[k], x)
                jax.block_until_ready(v)
                times[k].append(20 * n / (time.perf_counter() - t))
        result[n] = times
        print(
            "positions/s",
            n,
            {k: round(np.median(v)) for k, v in times.items()},
            flush=True,
        )
    return result


def evaluate(a):
    if jax.default_backend() != "gpu":
        raise RuntimeError("requires GPU")
    out = a.run
    meta = json.loads((out / "trial.json").read_text())
    p, excess = audit_data(a.source)
    models = {
        name: trial.load(out / f"{name}-{meta['updates']}.npz", name)
        for name in a.models
    }
    for name, w in models.items():
        if "policy" in a.tasks:
            result = play(w)
            stats = {"greedy": tactics(p, excess, greedy(w, p))}
            with (out / f"{name}-games.csv").open("w") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["panel", "seed", "moves", "score", "rank"])
                for panel, (start, n) in PANELS.items():
                    games = result[(result[:, 0] >= start) & (result[:, 0] < start + n)]
                    assert np.array_equal(games[:, 0], np.arange(start, start + n))
                    stats[panel] = table(games)
                    writer.writerows([panel, *row] for row in games)
            (out / f"{name}-eval.json").write_text(json.dumps(stats, indent=2))
            print(name, stats, flush=True)
        if "search" in a.tasks:
            counts = tactical_search(w, p, excess)
            (out / f"{name}-search.json").write_text(json.dumps(counts, indent=2))
            print("256", name, counts, flush=True)
    if "speed" in a.tasks:
        if set(models) != set(meta["params"]):
            raise ValueError("benchmark all models together")
        (out / "speed.json").write_text(json.dumps(throughput(models, p), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--models", nargs="+", choices=trial.ARMS, default=trial.ARMS)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["policy", "search", "speed"],
        default=["policy", "search", "speed"],
    )
    evaluate(parser.parse_args())
