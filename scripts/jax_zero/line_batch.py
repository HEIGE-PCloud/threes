"""Paired search throughput at different live game counts, with fixed work."""

import json
import time

import jax
import numpy as np

from . import architecture_trial as trial
from . import attention, distill_trial, efficiency, line_model, line_prepare, line_speed

WIDTHS = (8192, 4096, 2048)
MODELS = {3: "base", 6: "deep"}
ROUNDS = 12
SIZE = 8192
SIMS = 256


def split(states, keys, width):
    if width <= 0 or len(keys) % width:
        raise ValueError("uneven search batches")
    return [
        jax.tree.map(lambda x, i=i: x[i : i + width], (states, keys))
        for i in range(0, len(keys), width)
    ]


def timed(fn, weights, batches):
    # Dispatch the same total number of positions in every arm, then wait for
    # the last batch. No host transfer, slicing or compilation in the timings.
    start = time.perf_counter()
    outs = [fn(weights, states, keys)[0] for states, keys in batches]
    jax.block_until_ready(outs)
    return time.perf_counter() - start, outs


def compare(outs):
    actions = []
    for r in outs:
        if not np.isfinite(np.asarray(r.policy)).all() or np.any(
            np.asarray(r.visits).sum(1) != SIMS
        ):
            raise ValueError("incomplete search")
        actions.append(np.asarray(r.action))
    return np.concatenate(actions)


def summarize(rows):
    for r in rows.values():
        samples = np.asarray(r["seconds"])
        baseline = np.asarray(rows[f"{r['passes']}-8192"]["seconds"])
        if samples.shape != (ROUNDS,) or not np.all(
            np.isfinite(samples) & (samples > 0)
        ):
            raise ValueError("missing timing")
        ratios = baseline / samples
        r.update(
            positions_per_second=float(SIZE / np.median(samples)),
            relative_rate=float(np.median(ratios)),
            rate_range=[float(ratios.min()), float(ratios.max())],
        )


def run(a):
    s = line_prepare.Study(a)
    del s.settings["games"], s.settings["game_seed"]
    s.settings.update(
        widths=WIDTHS,
        passes=list(MODELS),
        simulations=SIMS,
        positions=SIZE,
        explore=True,
        rounds=ROUNDS,
        generation=48,
    )
    source = a.output.parent / "capacity"
    if (
        json.loads((source / "live.json").read_text())["phase"] != "Completed"
        or json.loads((source / "screen.json").read_text())["settings"]["study"]
        != "capacity"
    ):
        raise ValueError("incomplete capacity experiment")
    held = a.root / "gen-0048"
    distill_trial.verified(held, ["episodes.npy", "replay.zst"])
    states, keys, _ = efficiency.panel(held, SIZE, a.seed)
    batches = jax.block_until_ready({n: split(states, keys, n) for n in WIDTHS})
    fn = jax.jit(efficiency.policy("baseline", SIMS, True))
    weights = {}
    total = ROUNDS * len(WIDTHS) * len(MODELS)
    unit = "timed panels"
    for depth, model in MODELS.items():
        weights[depth] = attention.mixed(
            trial.restore(
                source / f"{model}-96000.npz", line_model.initialize(0, depth=depth)
            )
        )
        for width in WIDTHS:
            label = f"{depth} passes · {width:,} games"
            s.progress(f"Warmup · {label}", 0, total, unit)
            _, outs = timed(fn, weights[depth], batches[width])
            actions = compare(outs)
            if width == SIZE:
                reference = actions
            s.rows[f"{depth}-{width}"] = {
                "label": label,
                "passes": depth,
                "lanes": width,
                "seconds": [],
                "action_changes": int(np.count_nonzero(actions != reference)),
            }
    done = 0
    for i in range(ROUNDS):
        for k in line_speed.order(list(s.rows), i):
            row = s.rows[k]
            s.progress(f"Round {i + 1} · {row['label']}", done, total, unit)
            duration, _ = timed(fn, weights[row["passes"]], batches[row["lanes"]])
            row["seconds"].append(duration)
            done += 1
    summarize(s.rows)

    def rate(n):
        return " and ".join(
            f"{s.rows[f'{d}-{n}']['relative_rate']:.0%}" for d in MODELS
        )

    s.finish(
        f"With three and six passes, half the games kept {rate(4096)} of the speed. One quarter kept {rate(2048)}.",
        f"Compared with 8,192 games, 4,096 retained {rate(4096)} of throughput for three and six passes respectively. At 2,048 it was {rate(2048)}.",
        "Identical boards and search keys, split into one, two or four batches. Ranges cover 12 paired rounds. Action changes can arise from BF16 rounding. Excludes compilation, environment steps and training. This measures search speed only.",
        total,
        unit,
    )
