"""Warm, paired 256-simulation search timings on the same 8,192 boards."""

import json
import time

import jax
import numpy as np

from . import architecture_trial as trial
from . import attention, distill_trial, efficiency, line_model, line_replay_trial
from . import v1_eval as ev

BATCH = 8192
BUDGET = 256
ROUNDS = 8
REFERENCE = "transformer"


def order(names, n):
    """Counterbalance run position and adjacent pairs over two rotations."""
    i = n // 2 % len(names)
    shifted = names[i:] + names[:i]
    return shifted[::-1] if n % 2 else shifted


def summary(rows):
    ref = np.array(rows[REFERENCE]["seconds"])
    for row in rows.values():
        samples = np.array(row["seconds"])
        if len(samples) != len(ref) or not np.all(np.isfinite(samples) & (samples > 0)):
            raise ValueError("invalid timing")
        row.update(
            positions_per_second=float(BATCH / np.median(samples)),
            seconds_per_million=float(1e6 * np.median(samples) / BATCH),
            speedup=float(np.median(ref / samples)),
            speedup_range=[float(min(ref / samples)), float(max(ref / samples))],
        )


def run(a):
    a.output.mkdir(parents=True)
    started = time.time()
    source = a.output.parent / "capacity"
    meta = json.loads((source / "screen.json").read_text())
    if (
        meta["settings"]["study"] != "capacity"
        or json.loads((source / "live.json").read_text())["phase"] != "Completed"
    ):
        raise ValueError("missing capacity screen")
    total = (len(line_replay_trial.DEPTH) + 1) * ROUNDS

    def progress(phase, done=0):
        ev.save(
            a.output / "live.json",
            {
                "started": started,
                "time": time.time(),
                "phase": phase,
                "done": done,
                "total": total,
                "unit": "timed searches",
            },
        )

    progress("Reading held-out boards")
    original = a.root / "gen-0040"
    held = a.root / "gen-0048"
    distill_trial.verified(original, ["model.npz"])
    distill_trial.verified(held, ["replay.zst", "episodes.npy"])
    states, keys, _ = efficiency.panel(held, BATCH, a.seed)
    models = {REFERENCE: efficiency.checkpoint(original)}
    labels = {REFERENCE: "Gen 40 Transformer"}
    for arm, d in line_replay_trial.DEPTH.items():
        template = line_model.initialize(0, depth=d)
        models[arm] = attention.mixed(
            trial.restore(source / f"{arm}-96000.npz", template)
        )
        labels[arm] = f"Swipe lines · {d} passes"
    fn = jax.jit(efficiency.policy("baseline", BUDGET, True))
    rows = {}
    for k, w in models.items():
        progress(f"Compiling · {labels[k]}")
        warm, (r, _) = efficiency.elapsed(fn, (w, states, keys), 1)
        if not np.isfinite(np.asarray(r.policy)).all() or np.any(
            np.asarray(r.visits).sum(1) != BUDGET
        ):
            raise ValueError("incomplete search")
        rows[k] = {
            "label": labels[k],
            "params": sum(x.size for x in jax.tree.leaves(w)),
            "warmup_seconds": warm,
            "seconds": [],
        }
    for i in range(ROUNDS):
        for index, k in enumerate(order(list(models), i)):
            progress(f"Round {i + 1} · {labels[k]}", i * len(models) + index)
            duration, _ = efficiency.elapsed(fn, (models[k], states, keys), 1)
            rows[k]["seconds"].append(duration)
    summary(rows)
    comparisons = ", ".join(
        f"{d} passes {rows[k]['speedup']:.2f}×"
        for k, d in line_replay_trial.DEPTH.items()
    )
    info = {
        "settings": {
            "study": a.study,
            "batch": BATCH,
            "simulations": BUDGET,
            "explore": True,
            "seed": a.seed,
            "rounds": ROUNDS,
            "generation": 48,
            "jax": jax.__version__,
            "device": jax.devices()[0].device_kind,
        },
        "results": rows,
        "conclusion": f"At 256 simulations on 8,192 positions, relative to the original Gen 40 Transformer, search throughput was {comparisons}.",
        "note": "Median paired speed ratios across eight rounds with identical positions and random keys, with exploration enabled. Ranges show observed variation across rounds. Excludes compilation, environment steps, replay and training. Speed alone cannot establish playing strength.",
    }
    ev.save(a.output / "screen.json", info)
    progress("Completed", total)
