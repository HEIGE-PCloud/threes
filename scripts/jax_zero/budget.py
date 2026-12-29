"""Compare one continuous training cycle at several update budgets offline."""

import argparse
import csv
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from . import learn, network, rollout


@partial(jax.jit, static_argnames=("batch", "interval"))
def block(
    state,
    boards,
    other,
    key,
    lr,
    batch,
    budget,
    start,
    interval,
    *,
    valid_rows=None,
    adam_offset=0,
    start_fraction=1.0,
):
    def sample(key, tick):
        index_key, symmetry_key = random.split(random.fold_in(key, tick))
        idx = random.randint(
            index_key, (batch,), 0, len(boards) if valid_rows is None else valid_rows
        )
        rows = jnp.concatenate([boards[idx].astype(jnp.float32), other[idx]], axis=1)
        return rows, symmetry_key

    return learn.scan_updates(
        state,
        sample,
        key,
        lr,
        budget,
        start + jnp.arange(1, interval + 1),
        adam_offset=adam_offset,
        start_fraction=start_fraction,
    )


@jax.jit
def evaluate(weights, batches):
    def measure(x):
        policy, gain, final, aux = learn.loss_terms(weights, x)
        total = policy + gain + 0.5 * final + 0.25 * aux
        return jnp.stack([total, policy, gain, final, aux], axis=-1)

    return lax.map(measure, batches)


def collections(source, first, last, games):
    pools = []
    ids = []
    for i in range(first, last + 1):
        f = source / f"gen-{i:04}"
        ids.append(np.load(f / "episodes.npy")[:, 0])
        pools.append(learn.read(f / "self.bin"))
    if (
        any(len(x) != games for x in ids)
        or len(np.unique(np.concatenate(ids))) != len(ids) * games
    ):
        raise ValueError("expected disjoint complete collections")
    return pools


def pack(pools, size):
    # Keep all 34 fields exact while sharing a GPU with the live trainer.
    boards = np.empty((size, 16), dtype="u1")
    other = np.empty((size, 18), dtype="f")
    start = 0
    for pool in pools:
        end = start + len(pool)
        boards[start:end] = pool[:, :16]
        other[start:end] = pool[:, 16:]
        start = end
    return boards, other


def sample_probes(boards, other, hold, settings, samples, seed):
    size = len(boards)
    if samples > min(size, len(hold)):
        raise ValueError("insufficient evaluation positions")
    rng = np.random.default_rng(seed)
    train_idx = rng.choice(size, samples, replace=False)
    valid_idx = rng.choice(len(hold), samples, replace=False)
    train = np.concatenate([boards[train_idx], other[train_idx]], axis=1)
    valid = hold[valid_idx]
    ends = np.flatnonzero(hold[:, 31] == 1)
    if len(ends) != settings["games"]:
        raise ValueError("incomplete holdout")
    groups = np.searchsorted(ends, valid_idx)
    probes = np.concatenate([train, valid]).reshape(-1, settings["train_batch"], 34)
    return probes, groups


def load_replay(source, generation, settings, samples, seed):
    pools = collections(
        source, generation - settings["window"] + 1, generation + 1, settings["games"]
    )
    hold = pools.pop()
    boards, other = pack(pools, sum(map(len, pools)))
    probes, groups = sample_probes(boards, other, hold, settings, samples, seed)
    return jax.device_put((boards, other, probes)), groups


def greedy(w, gamma, settings):
    games = rollout.episodes(
        w,
        gamma,
        settings["validation_seed"],
        settings["validation_games"],
        settings["batch"],
        0,
        settings["chunk"],
        False,
    )
    return np.array(sorted((i, int(rows[-1, 32])) for i, rows in games))


def run(args):
    source, out, g = args.source, args.output, args.generation
    cfg = json.loads((source / "settings.json").read_text())
    if not cfg.get("continuous") or cfg.get("from_run") or g < cfg["window"] or g <= 1:
        raise ValueError("expected a full replay window from a fresh continuous run")
    if args.require_gpu and jax.default_backend() != "gpu":
        raise ValueError("GPU unavailable")
    batch = cfg["train_batch"]
    if args.samples % batch or any(b % args.interval for b in args.budgets):
        raise ValueError("use whole batches and whole logging intervals")
    out.mkdir(parents=True, exist_ok=False)
    w, gamma = network.load(source / f"gen-{g - 1:04}" / "model.npz")
    meta = json.loads((source / f"gen-{g:04}" / "metrics.json").read_text())
    seed = cfg["seed"] + (g - 1) * cfg["games"]
    lr = meta["learning_rate"]
    (boards, other, probes), groups = load_replay(source, g, cfg, args.samples, seed)
    if len(boards) != meta["replay_rows"] or gamma != cfg["discount"]:
        raise ValueError("replay or discount does not match")
    info = {
        "start": g - 1,
        "train": [g - cfg["window"] + 1, g],
        "holdout": g + 1,
        "seed": seed,
        "lr": lr,
        "discount": gamma,
        "positions": len(boards),
        "samples": args.samples,
        "batch": batch,
        "budgets": args.budgets,
        "interval": args.interval,
        "device": str(jax.devices()[0]),
    }
    print(info, flush=True)
    (out / "experiment.json").write_text(json.dumps(info, indent=2))
    zeros = jax.tree.map(jnp.zeros_like, w)
    terms = ["total", "policy", "gain", "final", "aux"]
    with (out / "curves.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["budget", "updates", "block_mean", "last_batch"]
            + [f"{split}_{k}" for split in ("train", "valid") for k in terms]
        )
        for budget in args.budgets:
            state = w, zeros, zeros
            t = time.monotonic()
            for tick in range(0, budget + 1, args.interval):
                mean = last = None
                if tick:
                    state, stats = block(
                        state,
                        boards,
                        other,
                        random.key(seed),
                        lr,
                        batch,
                        budget,
                        tick - args.interval,
                        args.interval,
                    )
                    stats = np.asarray(stats)
                    if not np.isfinite(stats).all():
                        raise FloatingPointError("nonfinite training step")
                    mean, last = stats[:, 0].mean(), stats[-1, 0]
                losses = np.asarray(evaluate(state[0], probes)).reshape(
                    2, args.samples, 5
                )
                if not np.isfinite(losses).all():
                    raise FloatingPointError("nonfinite probe")
                values = losses.mean(axis=1, dtype=np.float64)
                writer.writerow([budget, tick, mean, last, *values.ravel()])
                fp.flush()
                if tick % 5000 == 0 or tick == budget:
                    print(
                        budget,
                        tick,
                        values[:, 0],
                        round(time.monotonic() - t, 1),
                        flush=True,
                    )
                if tick in (0, budget):
                    sums = np.stack(
                        [
                            np.bincount(groups, weights=v, minlength=cfg["games"])
                            for v in losses[1].T
                        ],
                        axis=1,
                    )
                    np.savez(
                        out / f"loss-{tick}.npz",
                        sums=sums,
                        counts=np.bincount(groups, minlength=cfg["games"]),
                    )
            network.save(out / f"model-{budget}.npz", state[0], gamma)
    for budget in [0, *args.budgets]:
        model = w if budget == 0 else network.load(out / f"model-{budget}.npz")[0]
        scores = greedy(model, gamma, cfg)
        np.save(out / f"scores-{budget}.npy", scores)
        print(
            "greedy", budget, np.median(scores[:, 1]), scores[:, 1].mean(), flush=True
        )


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generation", type=positive, required=True)
    parser.add_argument(
        "--budgets", type=positive, nargs="+", default=[12000, 24000, 48000]
    )
    parser.add_argument("--interval", type=positive, default=1000)
    parser.add_argument("--samples", type=positive, default=131072)
    parser.add_argument("--require-gpu", action="store_true")
    run(parser.parse_args())
