"""Read-only measurements on a frozen Transformer checkpoint and real replay."""

import argparse
import ctypes
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import attention, game, network, search, v1_stream

GAMMA = 0.995
BUDGETS = (32, 64, 128, 256)


def decode(rows, turns):
    """Reconstruct the public state, including absolute turn before this swipe."""
    return game.State(
        rows[:, :16].astype("i"),
        rows[:, 16].astype("i") + 1,
        np.rint(rows[:, 17:20] * 4).astype("i"),
        turns.astype("i"),
        np.rint(rows[:, 21] * 21).astype("i"),
    )


def replay(folder, held=True):
    episodes = np.load(folder / "episodes.npy", allow_pickle=False)
    lengths = episodes[episodes[:, 6] == int(held), 1]
    with v1_stream.compressed(folder / "replay.zst", False) as f:
        training = v1_stream.get(f)
        rows = v1_stream.get(f)
        if not held:
            rows = training
    # The replay stores the number of turns remaining including the current one.
    if lengths.sum() != len(rows) or not np.array_equal(
        np.flatnonzero(rows[:, 31] == 1) + 1, lengths.cumsum()
    ):
        raise ValueError("episode/replay mismatch")
    turns = np.repeat(lengths, lengths) - rows[:, 31].astype("i")
    return rows, turns


def panel(folder, n, seed, held=True):
    rows, turns = replay(folder, held)
    ix = np.random.default_rng(seed).choice(len(rows), n, replace=False)
    states = decode(rows[ix], turns[ix])
    keys = jax.random.split(jax.random.key(seed), n)
    x = rows[ix, :26]
    return jax.device_put((states, keys, x))


def checkpoint(folder):
    return attention.mixed(trial.load(folder / "model.npz", "transformer-268k"))


def model(w, name):
    return w if name == "baseline" else network.Inference(w, name)


def policy(kind, sims, explore=False):
    """Return a traceable callable for a static tree or budget choice."""

    def run(w, states, keys):
        if kind in ("adaptive", "random"):
            from . import budget_search

            return budget_search.capped(
                w, states, keys, full=sims, mode=kind, gamma=GAMMA, explore=explore
            )
        if kind == "baseline":
            result = search.search(w, states, keys, sims, GAMMA, explore)
        else:
            from . import fast_tree

            result = fast_tree.search(w, states, keys, sims, GAMMA, explore, kind)
        return result, jnp.ones_like(result.action, dtype=bool)

    return run


def elapsed(fn, args, calls):
    start = time.perf_counter()
    for _ in range(calls):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - start) / calls, out


def compare(out, ref, forward):
    if forward:
        p, v = map(np.asarray, out)
        p0, v0 = map(np.asarray, ref)
        return {
            "max_policy_delta": float(np.abs(p - p0).max()),
            "mean_value_delta": float(np.abs(v - v0).mean()),
            "max_value_delta": float(np.abs(v - v0).max()),
            "action_changes": int(sum(p.argmax(1) != p0.argmax(1))),
        }
    (r, mask), (b, _) = jax.device_get((out, ref))
    return {
        "action_changes": int((r.action != b.action).sum()),
        "visit_changes": int((r.visits != b.visits).any(1).sum()),
        "mean_tv": float(np.abs(r.policy - b.policy).sum(1).mean() / 2),
        "full": int(mask.sum()),
        "total_delta": float(np.abs(r.total - b.total).max()),
    }


def capture(fn, args):
    # Only trace a warmed-up call in THIS process. No training process attachment.
    driver = ctypes.CDLL("libcuda.so.1")
    if driver.cuProfilerStart():
        raise RuntimeError("cuProfilerStart failed")
    try:
        jax.block_until_ready(fn(*args))
    finally:
        if driver.cuProfilerStop():
            raise RuntimeError("cuProfilerStop failed")


def benchmark(a):
    forward = a.mode == "forward"
    w = checkpoint(a.folder)
    states, keys, x = panel(a.folder, a.batch, a.seed)
    ref = None
    methods = {}
    summary = {}
    for variant in ["baseline", *a.variants]:
        if variant in methods:
            raise ValueError("duplicate variant")
        if forward:
            fn = jax.jit(network.predict)
            args = (model(w, variant), x)
        else:
            impl, _, tree = variant.partition("/")
            fn = jax.jit(policy(tree or "baseline", a.sims, a.explore))
            args = (model(w, impl), states, keys)
        _, out = elapsed(fn, args, 1)
        if a.trace:
            capture(fn, args)
            return
        if ref is None:
            ref = out
        stat = compare(out, ref, forward)
        print("warmed", variant, stat, flush=True)
        methods[variant] = fn, args
        summary[variant] = dict(stat, seconds=[])
    for i in range(a.rounds):
        order = list(methods)
        if i % 2:
            order.reverse()
        for variant in order:
            t, _ = elapsed(*methods[variant], a.calls)
            summary[variant]["seconds"].append(t)
    for name, data in summary.items():
        t = np.median(data["seconds"])
        data["positions_per_second"] = a.batch / t
        data["speedup"] = np.median(
            np.array(summary["baseline"]["seconds"]) / data["seconds"]
        )
        print(name, f"{a.batch / t:.1f}/s {data['speedup']:.3f}x")
    return summary


def decisions(a):
    """Nested caps paired with a second independent 256-simulation teacher."""
    from . import budget_search

    if a.explore or a.sims != 256 or a.variants or a.trace:
        raise ValueError("use the standard no-noise teacher with fixed 256 simulations")
    w = checkpoint(a.folder)
    prefixes = jax.jit(budget_search.snapshots)
    reference = jax.jit(policy("baseline", 256))
    records = []
    for offset in range(a.rounds):
        g = int(a.folder.name.split("-")[-1]) - offset
        folder = a.folder.with_name(f"gen-{g:04}")
        states, keys, x = panel(folder, a.batch, a.seed + offset)
        rebuilt = jax.vmap(lambda s: game.observation(s, game.actions(s.board)[0]))(
            states
        )
        np.testing.assert_allclose(rebuilt, x, atol=1e-6)
        caps = prefixes(w, states, keys)
        fresh = jax.random.split(jax.random.key(a.seed + 10000 + offset), a.batch)
        second, _ = reference(w, states, fresh)
        named = dict(zip(map(str, BUDGETS), caps, strict=True))
        for kind in ("random", "adaptive"):
            indices = budget_search.selected(caps[1].visits, keys, a.batch // 4, kind)
            mask = jnp.zeros(a.batch, bool).at[indices].set(True)
            named[kind] = jax.tree.map(
                lambda s, l, mask=mask: (
                    jnp.where(mask[:, None], l, s)
                    if l.ndim == 2
                    else jnp.where(mask, l, s)
                ),
                caps[1],
                caps[-1],
            )
        turns = np.asarray(states.moves)
        top = np.asarray(states.board).max(1)
        targets = [jax.device_get(t) for t in (caps[-1], second)]
        for segment, keep in (
            ("all", np.ones(a.batch, bool)),
            ("opening", turns < 200),
            ("1536+", top >= 12),
            ("6144+", top >= 14),
        ):
            if not keep.any():
                continue
            row = {"generation": g, "group": segment, "positions": int(keep.sum())}
            for name, result in named.items():
                y = jax.device_get(result)
                change = [(y.action != r.action)[keep] for r in targets]
                tv = [np.abs(y.policy - r.policy).sum(1)[keep] / 2 for r in targets]
                row[name] = {
                    "flips": int(change[0].sum()),
                    "independent_flips": int(change[1].sum()),
                    "tv": float(tv[0].mean()),
                    "independent_tv": float(tv[1].mean()),
                }
            if segment == "all":
                print(
                    g,
                    {k: (row[k]["flips"], row[k]["independent_flips"]) for k in named},
                )
            records.append(row)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--mode", choices=("forward", "search", "decisions"), default="forward"
    )
    p.add_argument("--variants", nargs="*", default=[])
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42021)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--calls", type=int, default=1)
    p.add_argument("--sims", type=int, default=256)
    p.add_argument("--explore", action="store_true")
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    if jax.default_backend() != "gpu":
        raise RuntimeError("requires GPU")
    if min(a.calls, a.batch, a.sims, a.rounds) < 1:
        p.error("expected positive batch, simulations, calls and rounds")
    metrics = decisions(a) if a.mode == "decisions" else benchmark(a)
    if not a.trace:
        info = dict(
            vars(a),
            folder=a.folder.name,
            device=jax.devices()[0].device_kind,
            jax=jax.__version__,
        )
        del info["output"]
        with a.output.open("x") as f:
            json.dump(
                {"settings": info, "results": metrics}, f, allow_nan=False, indent=2
            )
            f.write("\n")


if __name__ == "__main__":
    main()
