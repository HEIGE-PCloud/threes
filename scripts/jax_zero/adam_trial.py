"""Cross Adam persistence with the per-generation learning rate restart offline."""

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import budget, network

# Keep the training RNG and decay clock local even when bias correction carries.
ARMS = {
    "reset": (False, 1.0),
    "carry": (True, 1.0),
    "reset_low": (False, 0.2),
    "carry_low": (True, 0.2),
}
TERMS = ("total", "policy", "gain", "final", "aux")


def restart(state, carry, elapsed):
    if carry:
        return state, elapsed
    zeros = jax.tree.map(jnp.zeros_like, state[0])
    return (state[0], zeros, zeros), 0


def probe(out, writer, name, g, tick, weights, probes, groups, games, endpoint):
    losses = np.asarray(budget.evaluate(weights, probes)).reshape(2, len(groups), -1)
    if not np.isfinite(losses).all():
        raise FloatingPointError("nonfinite probe")
    means = losses.mean(axis=1, dtype=np.float64)
    writer.writerow([name, g, tick, *means.ravel()])
    if endpoint:
        sums = np.stack(
            [np.bincount(groups, weights=v, minlength=games) for v in losses[1].T],
            axis=1,
        )
        np.savez(
            out / f"loss-{name}-{g}.npz",
            sums=sums,
            counts=np.bincount(groups, minlength=games),
        )
    return means[:, 0]


def run(args):
    source, out, g = args.source, args.output, args.generation
    cfg = json.loads((source / "settings.json").read_text())
    width, batch, steps = cfg["window"], cfg["train_batch"], cfg["steps"]
    if not cfg.get("continuous") or cfg.get("from_run") or g < max(width, 2):
        raise ValueError("expected a full replay window from a fresh continuous run")
    if args.cycles > width or args.samples % batch or steps % args.block:
        raise ValueError(
            "need overlapping windows, whole probe batches and whole blocks"
        )
    if args.require_gpu and jax.default_backend() != "gpu":
        raise ValueError("GPU unavailable")
    if args.games:
        cfg["validation_games"] = args.games
    weights, gamma = network.load(source / f"gen-{g - 1:04}" / "model.npz")
    first, hold = g - width + 1, g + args.cycles + 1
    pools = budget.collections(source, first, hold, cfg["games"])
    holdout = pools.pop()
    cycles = []
    for i in range(args.cycles + 1):
        meta = json.loads((source / f"gen-{g + i:04}" / "metrics.json").read_text())
        size = sum(map(len, pools[i : i + width]))
        if (
            size != meta["replay_rows"]
            or steps != meta["updates"]
            or gamma != cfg["discount"]
            or meta["generation"] != g + i
        ):
            raise ValueError("snapshot does not match training configuration")
        cycles.append(
            {
                "generation": g + i,
                "rows": size,
                "lr": meta["learning_rate"],
                "seed": cfg["seed"] + (g + i - 1) * cfg["games"],
            }
        )
    capacity = max(x["rows"] for x in cycles)
    info = {
        "burn_in": g,
        "cycles": cycles,
        "train": [first + args.cycles, g + 1],
        "holdout": hold,
        "samples": args.samples,
        "steps": steps,
        "batch": batch,
        "arms": ARMS,
        "block": args.block,
        "device": str(jax.devices()[0]),
        "settings": cfg,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "experiment.json").write_text(json.dumps(info, indent=2))
    print("replaying", cycles, flush=True)
    start = time.monotonic()
    states = {"start": (weights, None, None)}
    with (out / "curves.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["arm", "generation", "updates"]
            + [f"{s}_{k}" for s in ("train", "valid") for k in TERMS]
        )
        for i, c in enumerate(cycles):
            n = g + i
            boards, other = budget.pack(pools[i : i + width], capacity)
            if i == 1:
                # Probe only collections shared by all experimental windows.
                skip = sum(map(len, pools[1 : args.cycles]))
                probes, groups = budget.sample_probes(
                    boards[skip : c["rows"]],
                    other[skip : c["rows"]],
                    holdout,
                    cfg,
                    args.samples,
                    c["seed"],
                )
                probes = jax.device_put(probes)
            boards, other = jax.device_put((boards, other))
            key = jax.random.key(c["seed"])
            for name, (carry, fraction) in (
                ARMS if i else {"start": (False, 1.0)}
            ).items():
                state, age = restart(states[name], carry, i * steps)
                if i:
                    probe(
                        out,
                        writer,
                        name,
                        n,
                        0,
                        state[0],
                        probes,
                        groups,
                        cfg["games"],
                        False,
                    )
                for tick in range(args.block, steps + 1, args.block):
                    state, stats = budget.block(
                        state,
                        boards,
                        other,
                        key,
                        c["lr"],
                        batch,
                        steps,
                        tick - args.block,
                        args.block,
                        valid_rows=c["rows"],
                        adam_offset=age,
                        start_fraction=fraction,
                    )
                    if not np.isfinite(np.asarray(stats)).all():
                        raise FloatingPointError("nonfinite update")
                    if i and (
                        tick <= 5 * args.block
                        or tick % (5 * args.block) == 0
                        or tick == steps
                    ):
                        values = probe(
                            out,
                            writer,
                            name,
                            n,
                            tick,
                            state[0],
                            probes,
                            groups,
                            cfg["games"],
                            tick == steps,
                        )
                        fp.flush()
                        if tick in (args.block, 1000, steps):
                            print(
                                n,
                                name,
                                tick,
                                values,
                                round(time.monotonic() - start, 1),
                                flush=True,
                            )
                network.save(out / f"model-{name}-{n}.npz", state[0], gamma)
                if i:
                    states[name] = state
                else:
                    states = dict.fromkeys(ARMS, state)
                    print(
                        "reconstructed",
                        g,
                        "last batch loss",
                        float(stats[-1, 0]),
                        flush=True,
                    )
            boards.delete()
            other.delete()
    for path in sorted(out.glob("model-*.npz")):
        scores = budget.greedy(network.load(path)[0], gamma, cfg)
        np.save(
            out / path.name.replace("model-", "scores-").replace(".npz", ".npy"), scores
        )
        print(
            path.stem,
            "greedy",
            np.median(scores[:, 1]),
            scores[:, 1].mean(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--generation",
        type=budget.positive,
        required=True,
        help="cycle to replay before branching",
    )
    parser.add_argument("--cycles", type=budget.positive, default=2)
    parser.add_argument("--block", type=budget.positive, default=100)
    parser.add_argument("--samples", type=budget.positive, default=131072)
    parser.add_argument(
        "--games",
        type=budget.positive,
        help="override the number of paired greedy deals",
    )
    parser.add_argument("--require-gpu", action="store_true")
    run(parser.parse_args())
