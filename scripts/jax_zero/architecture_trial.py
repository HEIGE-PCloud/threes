"""Matched offline training. All networks see identical samples and symmetries."""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
from jax import random

from . import attention, budget, network

ARMS = ("cnn-134k", "transformer", "hybrid")
TERMS = ("total", "policy", "gain", "final", "aux")


def init(name, seed):
    if name in network.ARCHITECTURES:
        return network.initialize(seed, name)
    return attention.initialize(seed, name)


def save(path, w):
    arrays = jax.tree.leaves(jax.device_get(w))
    if not all(np.isfinite(x).all() for x in arrays):
        raise FloatingPointError(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, *arrays)
    tmp.replace(path)


def load(path, name):
    return restore(path, init(name, 0))


def restore(path, template):
    leaves, structure = jax.tree.flatten(template)
    with np.load(path, allow_pickle=False) as f:
        a = [f[f"arr_{i}"] for i in range(len(leaves))]
        if len(f) != len(a) or any(
            x.shape != y.shape or x.dtype != y.dtype or not np.isfinite(y).all()
            for x, y in zip(leaves, a, strict=True)
        ):
            raise ValueError(path)
    return jax.device_put(jax.tree.unflatten(structure, a))


def trial(a):
    if jax.default_backend() != "gpu":
        raise RuntimeError("requires GPU")
    if a.steps % a.interval or a.steps < 1 or a.batch < 1:
        raise ValueError("invalid update counts")
    cfg = json.loads((a.source / "settings.json").read_text())
    if cfg["discount"] != 0.995 or cfg["simulations"] != 256:
        raise ValueError("unexpected replay")
    held = budget.collections(a.source, 151, 160, 2048)
    pools = held[:8]
    rows = sum(map(len, pools))
    boards, other = jax.device_put(budget.pack(pools, rows))
    rng = np.random.default_rng(331)
    test = np.concatenate(held[8:])
    probes = jax.device_put(
        np.concatenate(
            [
                test[rng.choice(len(test), 131072, replace=False)],
                np.concatenate(pools)[rng.choice(rows, 32768, replace=False)],
            ]
        ).reshape(-1, 1024, 34)
    )
    info = {
        "train_rows": rows,
        "heldout_rows": len(test),
        "seed": a.seed,
        "batch": a.batch,
        "updates": a.steps,
        "lr": a.lr,
        "interval": a.interval,
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "train": [151, 158],
        "valid": [159, 160],
        "valid_probe": 131072,
        "train_probe": 32768,
        "params": {
            k: sum(t.size for t in jax.tree.leaves(init(k, a.seed))) for k in ARMS
        },
    }
    print(info, flush=True)
    a.output.mkdir(exist_ok=True, parents=True)
    meta = a.output / "trial.json"
    if meta.exists() and json.loads(meta.read_text()) != info:
        raise ValueError("inconsistent run")
    meta.write_text(json.dumps(info, indent=2))
    for name in a.models:
        log = a.output / (name + ".jsonl")
        if log.exists():
            raise FileExistsError(log)
        w = init(name, a.seed)
        z = jax.tree.map(lambda x: x * 0, w)
        state = (w, z, z)
        print("starting", name, flush=True)
        with log.open("x") as out:
            for start in range(0, a.steps, a.interval):
                t = time.perf_counter()
                state, stats = budget.block(
                    state,
                    boards,
                    other,
                    random.key(a.seed + 1),
                    a.lr,
                    a.batch,
                    a.steps,
                    start,
                    a.interval,
                )
                losses = np.asarray(stats)
                elapsed = time.perf_counter() - t
                if not np.isfinite(losses).all():
                    raise FloatingPointError(name)
                terms = np.asarray(budget.evaluate(state[0], probes)).reshape(-1, 5)
                if not np.isfinite(terms).all():
                    raise FloatingPointError("probe")
                end = start + a.interval
                if end in (3000, 6000, a.steps):
                    save(a.output / f"{name}-{end}.npz", state[0])
                line = {
                    "model": name,
                    "step": end,
                    "seconds": round(elapsed, 3),
                    "train_loss": float(losses[:, 0].mean()),
                    "grad_norm": float(losses[:, 1].mean()),
                }
                for tag, x in [("valid", terms[:131072]), ("train", terms[131072:])]:
                    line.update(
                        {
                            tag + "_" + k: float(v)
                            for k, v in zip(
                                TERMS, x.mean(0, dtype=np.float64), strict=True
                            )
                        }
                    )
                print(json.dumps(line), file=out, flush=True)
                print(
                    name,
                    end,
                    "seconds",
                    line["seconds"],
                    "valid",
                    round(line["valid_total"], 5),
                    "policy",
                    round(line["valid_policy"], 5),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--interval", type=int, default=1000)
    p.add_argument("--seed", type=int, default=381)
    p.add_argument("--lr", type=float, default=0.0004)
    trial(p.parse_args())
