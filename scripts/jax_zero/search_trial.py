"""Measure frozen CNNs at several search budgets on the same finite deals."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import network, rollout


def stack(items):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *items)


def paired_games(models, gamma, seed, games, simulations, moves, progress=None):
    """One streaming rollout per model. New IDs after the last deal are padding."""
    weights = stack(models)
    stream = stack([rollout.start(jnp.uint32(seed), games)] * len(models))
    advance = jax.vmap(rollout.chunk, in_axes=(0, 0, None, None, None, None, None))
    limit = seed + games
    turn = 0
    remaining = np.full(len(models), games)
    while remaining.max():
        stream, events = advance(
            stream, weights, simulations, gamma, False, moves, True
        )
        events = jax.device_get(events)
        if not np.isfinite(events.rows).all():
            raise FloatingPointError("nonfinite rollout")
        for model, t, lane in zip(*np.nonzero(events.done & (events.ids < limit))):
            pos = model, t, lane
            remaining[model] -= 1
            yield (
                model,
                int(events.ids[pos]),
                turn + int(t) + 1,
                int(events.points[pos]),
                int(events.rank[pos]),
            )
        turn += moves
        if progress is not None:
            progress(turn, games - remaining)
        # Shrink all batches together. Each model preserves its own active deals.
        width = stream.ids.shape[1]
        if width >= 128 and 0 < remaining.max() <= width // 8:
            index = jnp.argsort(stream.ids, axis=1)[:, : width // 8]

            def select(a, index=index):
                return a[jnp.arange(len(models))[:, None], index]

            stream = rollout.Stream(
                select(stream.ids), jax.tree.map(select, stream.states), stream.next_id
            )


def run(args):
    if args.require_gpu and jax.default_backend() != "gpu":
        raise ValueError("GPU unavailable")
    if (
        min(args.simulations) < 0
        or min(args.generations) < 1
        or min(args.games, args.chunk) < 1
    ):
        raise ValueError("invalid generations, games, chunk or budgets")
    if len(set(args.generations)) != len(args.generations) or len(
        set(args.simulations)
    ) != len(args.simulations):
        raise ValueError("duplicate generation or simulation budget")
    if args.seed < 0 or args.seed + args.games * 2 >= 2**32:
        raise ValueError("invalid game seeds")
    paths = [args.source / f"gen-{g:04}" / "model.npz" for g in args.generations]
    models, discounts = zip(*(network.load(p) for p in paths))
    if (
        len(set(discounts)) != 1
        or len({network.architecture_of(w) for w in models}) != 1
    ):
        raise ValueError("expected a common architecture and discount")
    gamma = discounts[0]
    info = {
        **vars(args),
        "source": str(args.source),
        "output": str(args.output),
        "discount": gamma,
        "explore": False,
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "architecture": network.architecture_of(models[0]),
        "sha256": {
            g: hashlib.sha256(p.read_bytes()).hexdigest()
            for g, p in zip(args.generations, paths)
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "settings.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)
    for sims in args.simulations:
        started = time.monotonic()

        def progress(turn, done, sims=sims, started=started):
            if turn % (args.chunk * 8) == 0 or done.min() == args.games:
                print(
                    f"sims={sims} move={turn} finished={done.tolist()} elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )

        f = args.output / f"games-{sims}.csv"
        seen = set()
        with f.with_suffix(".partial").open("x", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                ["generation", "simulations", "seed", "moves", "score", "rank"]
            )
            for m, seed, moves, score, rank in paired_games(
                models, gamma, args.seed, args.games, sims, args.chunk, progress
            ):
                if (m, seed) in seen or not args.seed <= seed < args.seed + args.games:
                    raise ValueError("duplicate or unexpected deal")
                seen.add((m, seed))
                writer.writerow([args.generations[m], sims, seed, moves, score, rank])
                fp.flush()
        if len(seen) != args.games * len(models):
            raise ValueError("missing deals")
        f.with_suffix(".partial").rename(f)
        rows = np.genfromtxt(f, names=True, delimiter=",", ndmin=1)
        for g in args.generations:
            scores = rows["score"][rows["generation"] == g]
            print(sims, g, scores.mean(), np.median(scores), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--generations", nargs="+", type=int, default=[25, 45, 65])
    p.add_argument("--simulations", nargs="+", type=int, default=[0, 32, 256])
    p.add_argument("--seed", type=int, default=30000000)
    p.add_argument("--games", type=int, default=512)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--require-gpu", action="store_true")
    run(p.parse_args())
