"""Study how to turn the same stored search visits into a stronger greedy policy.

Start each arm from the same full optimizer checkpoint or the same new
swipe-line network. The frozen reference remains the Transformer. Replay rows, sample
order, augmentation, learning rate and outcome targets stay paired. The
quarter arm changes only the weights on the two score losses. Other arms
change only the policy target columns. All evaluations use the standard loss.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import attention, budget, efficiency, efficiency_trial, network, scale_trial
from . import v1_eval as ev
from . import v1_metrics as metrics

TARGETS = ("visits", "mild", "square", "correct")


def target(p, method, prior=None):
    """Return normalized targets without allocating mass to unvisited actions."""
    if method == "visits":
        return p
    if method == "mild":
        q = p * jnp.sqrt(p)
    elif method == "square":
        q = p * p
    elif method == "correct":
        # Amplify the direction of the change from a frozen reference,
        # with bounded ratios to limit noise on unlikely actions.
        if prior is None:
            raise ValueError("correction requires frozen probabilities")
        q = p * jnp.clip(p / jnp.maximum(prior, 1e-6), 0.5, 2.0)
    else:
        raise ValueError(method)
    return q / q.sum(-1, keepdims=True)


def verified(folder, files):
    checks = json.loads((folder / "hashes.json").read_text())
    for name in files:
        with (folder / name).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != checks[name]:
            raise ValueError(f"checksum mismatch: {folder / name}")


def data(root, first, last):
    trains, held = [], []
    for g in range(first, last + 1):
        folder = root / f"gen-{g:04}"
        verified(folder, ["episodes.npy", "replay.zst"])
        trains.append(efficiency.replay(folder, held=False)[0])
        held.append(efficiency.replay(folder)[0])
    n = sum(map(len, trains))
    boards, other = budget.pack(trains, n)
    return jax.device_put((boards, other)), np.concatenate(held)


@jax.jit
def frozen_prior(model, boards, other):
    def predict(batch):
        board, tail = batch
        x = jnp.concatenate((board.astype(jnp.float32), tail[:, :10]), axis=1)
        return network.predict(model, x)[0]

    n = len(boards)

    def chunks(x):
        return jnp.pad(x, ((0, -n % 8192), (0, 0))).reshape(-1, 8192, x.shape[1])

    return jax.lax.map(predict, (chunks(boards), chunks(other))).reshape(-1, 4)[:n]


def relabel(other, method, prior):
    p = target(other[:, 10:14], method, prior)
    return other.at[:, 10:14].set(p)


def measure(model, valid, seed, count):
    games = efficiency_trial.play(model, count, seed)
    summary = ev.summary(games)
    if valid is not None:
        policy = np.asarray(metrics.predict(attention.mixed(model), valid)[0])
        summary["loss"] = metrics.losses(model, valid)
        summary["imitation"] = metrics.compare(policy, valid[:, 26:30])
    return games, summary


def fit(a):
    started = time.time()

    def progress(phase, done=0, **extra):
        ev.save(
            a.output / "live.json",
            {
                "started": started,
                "time": time.time(),
                "phase": phase,
                "done": done,
                "total": max(a.steps) * len(a.methods),
                **extra,
            },
        )

    progress("Reading replay")
    folder = a.root / f"gen-{a.generation:04}"
    verified(folder, ["state.npz"])
    teacher = trial.restore(
        folder / "state.npz", scale_trial.initial(trial.init(ev.NAME, 402))
    )
    initial = (
        scale_trial.initial(trial.init("lines", a.seed)) if a.scratch_lines else teacher
    )
    (boards, other), held = data(a.root, a.first, a.last)
    valid = metrics.sample(
        held, max(1024, min(65536, len(held) // 1024 * 1024)), a.seed
    )
    config = dict(
        vars(a),
        root=a.root.name,
        output=a.output.name,
        positions=len(boards),
        held=len(valid),
        age=int(initial[-1]),
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        train_batch=scale_trial.BATCH,
    )
    info = {"settings": config, "results": {}}
    print(config)
    progress("Evaluating initial model")
    warm_games, info["results"]["initial"] = measure(
        initial[3], valid, a.game_seed, a.games
    )
    print("initial", info["results"]["initial"]["mean_score"])
    ev.save(a.output / "screen.json", info)
    np.save(a.output / "initial.npy", warm_games)
    key = jax.random.key(a.seed + 1 if a.scratch_lines else a.seed)

    def block(state, x, method="visits"):
        weight = None
        if "quarter" in a.methods:
            weight = 0.25 if method == "quarter" else 1.0
        return jax.block_until_ready(
            scale_trial.block(
                state,
                boards,
                x,
                key,
                bf16=True,
                online=not a.scratch_lines,
                score_weight=weight,
            )
        )

    progress("Compiling training step")
    block(initial, other)
    prior = None
    if "correct" in a.methods:
        progress("Computing frozen policy")
        start = time.monotonic()
        prior = frozen_prior(
            attention.mixed(teacher[3]), boards, other
        ).block_until_ready()
        info["prior_seconds_including_compile"] = time.monotonic() - start
    reference = {}
    for i, method in enumerate(a.methods):
        progress("Preparing targets", i * max(a.steps), method=method)
        state = initial
        start = time.monotonic()
        x = (
            other
            if method in ("visits", "quarter")
            else relabel(other, method, prior).block_until_ready()
        )
        prepare = time.monotonic() - start
        sec = 0.0
        for step in range(1000, max(a.steps) + 1, 1000):
            start = time.monotonic()
            state, stats = block(state, x, method)
            sec += time.monotonic() - start
            if not np.isfinite(np.asarray(stats)).all():
                raise FloatingPointError(method)
            progress(
                "Evaluating" if step in a.steps else "Training",
                i * max(a.steps) + step,
                method=method,
                step=step,
                rate=step / sec,
                loss=float(np.asarray(stats)[:, 0].mean()),
            )
            if step not in a.steps:
                continue
            name = f"{method}-{step}"
            games, row = measure(state[3], valid, a.game_seed, a.games)
            if method == "visits":
                reference[step] = games
            row.update(
                train_seconds=sec,
                prepare_seconds=prepare,
                vs_initial=efficiency_trial.paired(games, warm_games),
                vs_visits=efficiency_trial.paired(games, reference[step]),
            )
            info["results"][name] = row
            trial.save(a.output / f"{name}.npz", state[3])
            np.save(a.output / f"{name}.npy", games)
            ev.save(a.output / "screen.json", info)
            print(
                name,
                round(sec, 2),
                round(row["mean_score"]),
                row["reached"],
                [round(z) for z in row["vs_visits"]],
                flush=True,
            )
    progress("Completed", len(a.methods) * max(a.steps))


def confirm(a):
    summary = {"games": a.games, "seed": a.game_seed, "results": {}}
    control = None
    for name in a.models:
        model = trial.load(a.output / f"{name}.npz", a.architecture)
        games, row = measure(model, None, a.game_seed, a.games)
        if control is None:
            control = games
        row["vs_control"] = efficiency_trial.paired(games, control)
        summary["results"][name] = row
        print(name, row["mean_score"], row["reached"], row["vs_control"])
        np.save(a.output / f"{name}-confirm-{a.game_seed}.npy", games)
    ev.save(a.output / f"confirm-{a.game_seed}.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fit")
    f.add_argument("root", type=Path)
    f.add_argument("--generation", type=int, default=40)
    f.add_argument("--first", type=int, default=41)
    f.add_argument("--last", type=int, default=43)
    f.add_argument("--steps", type=int, nargs="+", default=[3000, 12000])
    f.add_argument(
        "--methods", nargs="+", choices=(*TARGETS, "quarter"), default=list(TARGETS)
    )
    f.add_argument("--seed", type=int, default=10701)
    f.add_argument(
        "--scratch-lines",
        action="store_true",
        help="Fit identical new swipe-line networks with the offline schedule and a frozen Transformer reference",
    )
    c = sub.add_parser("confirm")
    c.add_argument("--models", nargs="+", required=True)
    for parser in (f, c):
        parser.add_argument("output", type=Path)
        parser.add_argument("--games", type=int, default=4096 if parser is f else 16384)
        parser.add_argument(
            "--game-seed", type=int, default=735000000 if parser is f else 736000000
        )
    a = p.parse_args()
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    if a.games < 2:
        p.error("expected at least two games")
    if a.action == "fit":
        if (
            a.first <= a.generation
            or a.last < a.first
            or any(s < 1 or s % 1000 for s in a.steps)
        ):
            p.error("use fresh generations and positive multiples of 1000")
        if a.methods[0] != "visits" or len(set(a.methods)) != len(a.methods):
            p.error("use visits first and unique methods")
        a.output.mkdir(parents=True)
        fit(a)
    else:
        discovery = json.loads((a.output / "screen.json").read_text())["settings"]
        a.architecture = "lines" if discovery.get("scratch_lines") else ev.NAME
        if max(a.game_seed, discovery["game_seed"]) < min(
            a.game_seed + a.games, discovery["game_seed"] + discovery["games"]
        ):
            p.error("confirm on disjoint games")
        if (a.output / f"confirm-{a.game_seed}.json").exists():
            p.error("confirmation file exists")
        confirm(a)


if __name__ == "__main__":
    main()
