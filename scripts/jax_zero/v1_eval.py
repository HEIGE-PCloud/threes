"""Paired full-game benchmarks for fixed Transformer checkpoints."""

import argparse
import fcntl
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import attention, network, rollout

NAME = "transformer-268k"
SEED = 30000000


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def summary(games):
    _, moves, scores, ranks = np.asarray(games).T
    reached = [int(sum(ranks >= i)) for i in range(12, 16)]
    return {
        "games": len(games),
        "mean_score": float(scores.mean()),
        "median_score": float(np.median(scores)),
        "max_score": int(scores.max()),
        "mean_moves": float(moves.mean()),
        "positions": int(moves.sum()),
        "reached": reached,
        "wins": reached[-1],
        "early": int(sum(moves < 200)),
        "percentiles": np.percentile(scores, [10, 25, 75, 90]).tolist(),
        "histogram": np.histogram(
            scores,
            bins=[0, 10000, 25000, 50000, 100000, 200000, 400000, 800000, np.inf],
        )[0].tolist(),
        "tiles": np.bincount(ranks.astype(int), minlength=16).tolist(),
    }


def play(model, sims, count, report, seed=SEED, *, tree="baseline"):
    stream = rollout.start(jnp.uint32(seed), count)
    result = np.zeros((count, 4), dtype=np.int64)
    gamma = 1.0 if network.scalar_score(model) else 0.995
    for turn in range(0, 20000, 16):
        stream, ev = rollout.chunk(stream, model, sims, gamma, False, 16, True, tree)
        ids, done, points, ranks = jax.device_get((ev.ids, ev.done, ev.points, ev.rank))
        t, lane = np.nonzero(done & (ids < seed + count))
        idx = ids[t, lane] - seed
        result[idx] = np.column_stack(
            (ids[t, lane], turn + t + 1, points[t, lane], ranks[t, lane])
        )
        finished = int(np.count_nonzero(result[:, 0]))
        if turn % 128 == 0 or finished == count:
            report(sims, turn + 16, finished, count)
        if finished == count:
            np.testing.assert_array_equal(result[:, 0], np.arange(seed, seed + count))
            return result
    raise RuntimeError("unfinished game")


def run(path, out, budgets, count):
    if jax.default_backend() != "gpu":
        raise RuntimeError("requires GPU")
    out.mkdir(parents=True, exist_ok=True)
    w = attention.mixed(trial.load(path, NAME))
    for n in budgets:
        dest = out / f"search-{n}.json"
        if dest.exists():
            continue
        start = time.monotonic()

        def report(sims, turn, done, total, start=start):
            status = {
                "simulations": sims,
                "moves": turn,
                "done": done,
                "games": total,
                "seconds": round(time.monotonic() - start, 1),
            }
            print(status, flush=True)
            save(out / "live.json", status)

        games = play(w, n, count, report)
        np.savetxt(
            out / f"search-{n}.csv",
            games,
            fmt="%d",
            delimiter=",",
            header="id,moves,score,rank",
            comments="",
        )
        stats = summary(games) | {
            "simulations": n,
            "seed": SEED,
            "seconds": time.monotonic() - start,
        }
        save(dest, stats)
        print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 256, 32, 128, 512])
    p.add_argument("--count", type=int, default=256)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (a.out / "live.json").unlink(missing_ok=True)
        run(a.model, a.out, a.budgets, a.count)
