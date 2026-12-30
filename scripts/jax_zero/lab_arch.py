"""Matched BF16 scratch fits on frozen replay, with paired zero-search games."""

import argparse
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import distill_trial as dt
from . import efficiency_trial, scale_trial, v1_eval, v1_metrics

MODELS = ("standard", "lines", "gated", "rms", "both")


def reaches_budget(seconds, budget, final):
    # The fastest models can exhaust all updates just short of the control
    # time. Keep the final measurement when it is within 5% on the low side.
    return seconds >= budget or (final and seconds >= 0.95 * budget)


def fit(a):
    a.output.mkdir(parents=True)
    started = time.time()
    total = len(a.models) * max(a.steps)

    def progress(phase, done=0, **extra):
        v1_eval.save(
            a.output / "live.json",
            dict(
                started=started,
                time=time.time(),
                phase=phase,
                done=done,
                total=total,
                **extra,
            ),
        )

    progress("Reading replay")
    (boards, other), held = dt.data(a.root, 41, 43)
    valid = v1_metrics.sample(held, 65536, 880)
    settings = dict(
        vars(a),
        root=a.root.name,
        output=a.output.name,
        positions=len(boards),
        held=len(valid),
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        train_batch=scale_trial.BATCH,
    )
    info = {"settings": settings, "results": {}}
    print(settings, flush=True)
    key = jax.random.key(a.seed + 1)

    def block(state):
        return jax.block_until_ready(
            scale_trial.block(state, boards, other, key, bf16=True)
        )

    controls = {}
    control_time = 0
    for i, name in enumerate(a.models):
        base = i * max(a.steps)
        progress("Compiling training step", base, method=name)
        weights = trial.init(v1_eval.NAME if name == "standard" else name, a.seed)
        params = sum(w.size for w in jax.tree.leaves(weights))
        if abs(params / 268126 - 1) > 0.02:
            raise ValueError(f"{name}: parameter budget exceeded")
        state = scale_trial.initial(weights)
        start = time.monotonic()
        block(state)
        warmup = time.monotonic() - start
        sec = 0.0
        at_time = False
        for step in range(1000, max(a.steps) + 1, 1000):
            start = time.monotonic()
            state, stats = block(state)
            sec += time.monotonic() - start
            stats = np.asarray(stats)
            if not np.isfinite(stats).all():
                raise FloatingPointError(name)
            # Take the first whole 1k checkpoint reaching the control's
            # midpoint time in addition to all equal-update checkpoints.
            matched = (
                not at_time
                and i > 0
                and reaches_budget(sec, control_time, step == max(a.steps))
            )
            if matched:
                at_time = True
            evaluate = step in a.steps or matched
            progress(
                "Evaluating" if evaluate else "Training",
                base + step,
                method=name,
                step=step,
                rate=step / sec,
                loss=float(stats[:, 0].mean()),
            )
            if not evaluate:
                continue
            games, row = dt.measure(state[3], valid, a.game_seed, a.games)
            if not i:
                controls[step] = games
                if step == a.steps[len(a.steps) // 2]:
                    control_time = sec
            row.update(params=params, train_seconds=sec, warmup_seconds=warmup)
            if step in controls:
                row["vs_control"] = efficiency_trial.paired(games, controls[step])
            if matched:
                center = a.steps[len(a.steps) // 2]
                row.update(
                    time_control_step=center,
                    time_control_seconds=control_time,
                    vs_time=efficiency_trial.paired(games, controls[center]),
                )
            tag = f"{name}-{step}"
            np.save(a.output / f"{tag}.npy", games)
            trial.save(a.output / f"{tag}.npz", state[3])
            info["results"][tag] = row
            print(
                tag,
                params,
                round(sec, 2),
                round(row["mean_score"]),
                row["loss"]["total"],
                flush=True,
            )
            v1_eval.save(a.output / "screen.json", info)
    progress("Completed", total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--study",
        choices=(
            "architecture",
            "policy-search",
            "window",
            "rotation",
            "rates",
            "balance",
            "weights",
            "weight-search",
            "full-search",
            "depth-search",
            "swap",
            "capacity",
            "speed",
            "actor-batch",
            "deep-routing",
            "routing-time",
            "routing-student",
            "routing-play",
            "routing-confirm",
            "routing-breadth",
            "recency",
            "outcomes",
            "outcome-screen",
            "outcome-full",
            "outcome-puct",
            "tile-weights",
            "tile-confirm",
            "tile-control",
            "update-grid",
            "play-budget",
            "visit-budget",
            "auxiliary",
            "aux-replication",
        ),
        default="architecture",
    )
    p.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    p.add_argument("--seed", type=int, default=11400)
    p.add_argument("--game-seed", type=int, default=738000000)
    p.add_argument("--games", type=int, default=4096)
    p.add_argument("--steps", type=int, nargs="+", default=[6000, 12000, 24000])
    a = p.parse_args()
    if a.games < 2 or a.models[0] != "standard" or len(set(a.models)) != len(a.models):
        p.error("use standard first, unique models and at least two games")
    if sorted(set(a.steps)) != a.steps or any(s <= 0 or s % 1000 for s in a.steps):
        p.error("use increasing positive multiples of 1000")
    if jax.default_backend() != "gpu":
        p.error("requires GPU")
    if a.study == "architecture":
        fit(a)
    elif a.study == "auxiliary":
        from . import line_auxiliary

        line_auxiliary.run(a)
    elif a.study == "aux-replication":
        from . import line_auxiliary

        line_auxiliary.replicate(a)
    elif a.study in (
        "tile-weights",
        "tile-confirm",
        "tile-control",
        "update-grid",
        "recency",
        "play-budget",
        "visit-budget",
    ):
        from . import line_prepare

        line_prepare.run(a)
    elif a.study in ("outcomes", "outcome-screen", "outcome-full", "outcome-puct"):
        from . import line_outcomes

        line_outcomes.run(a)
    elif a.study in ("policy-search", "weight-search", "full-search", "depth-search"):
        from . import line_search_trial

        line_search_trial.run(a)
    elif a.study == "speed":
        from . import line_speed

        line_speed.run(a)
    elif a.study in ("deep-routing", "routing-time"):
        from . import line_adaptive

        line_adaptive.run(a)
    elif a.study in (
        "routing-student",
        "routing-play",
        "routing-confirm",
        "routing-breadth",
    ):
        from . import line_routing_trial

        line_routing_trial.run(a)
    elif a.study == "actor-batch":
        from . import line_batch

        line_batch.run(a)
    elif a.study == "swap":
        from . import line_swap

        line_swap.run(a)
    elif a.study == "balance":
        from . import line_balance

        line_balance.run(a)
    else:
        from . import line_replay_trial

        line_replay_trial.run(a)


if __name__ == "__main__":
    main()
