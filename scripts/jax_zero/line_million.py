"""Compare two Swipe-Line sizes on frozen replay, without starting an actor."""

import argparse
import fcntl
import hashlib
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import efficiency_trial, line_actor, line_model, line_train, search, v1
from . import scale_trial as scale
from . import v1_eval as ev
from . import v1_metrics as metrics
from . import v1_stream as streams

MODELS = {
    "large": {"depth": 6, "width": 48, "line_hidden": 352},
    "base": {"depth": 3, "width": 32, "line_hidden": 224},
}
STEPS = (48000, 96000, 192000, 384000)
SEED = 42162
PANEL = 1704210000
GAMES = 2048
FIRST, LAST = 134, 163
MANIFEST = "57b3fbf4e30684b83da346682395c7a5cd9e2c74e3211902a18d8edf4ca2c337"


def groups(root, live):
    paths = [v1.folder(root, i) for i in range(FIRST, LAST + 1)]
    digest = hashlib.sha256()
    for path in paths:
        digest.update((path / "hashes.json").read_bytes())
    if digest.hexdigest() != MANIFEST:
        raise ValueError("wrong replay manifests")
    train, held, seen = [], [], set()
    for i, path in enumerate(paths, FIRST):
        live("Checking replay", generation=i)
        checks = v1.read(path / "hashes.json")
        for file in ("episodes.npy", "replay.zst"):
            if v1.digest(path / file) != checks[file]:
                raise ValueError(f"bad replay {path}/{file}")
        with streams.compressed(path / "replay.zst", False) as stream:
            rows, valid = streams.get(stream), streams.get(stream)
        line_train.check_group(path, i, rows, valid, seen)
        train.append(rows)
        held.append(valid)
    if not seen.isdisjoint(range(PANEL, PANEL + GAMES)):
        raise ValueError("game panel overlaps replay")
    return train, held


def replay(root, live):
    train, held = groups(root, live)
    count, probe, inputs = v1.packed(train)
    return inputs, count, probe, np.concatenate(held)


def probes(valid):
    # Column 31 counts down to one. Split by actual moves since each deal.
    end = np.flatnonzero(valid[:, 31] == 1) + 1
    lengths = np.diff(np.r_[0, end])
    turn = np.repeat(lengths, lengths) - valid[:, 31]
    return {
        "overall": metrics.sample(valid, 65536, SEED),
        "opening": metrics.sample(valid[turn < 400], 32768, SEED),
        "late": metrics.sample(valid[turn >= 1200], 32768, SEED),
    }


def evaluate(w, sample):
    policy = np.asarray(metrics.predict(line_model.mixed(w), sample)[0])
    return metrics.losses(w, sample, line_train.WEIGHT) | metrics.compare(
        policy, sample[:, 26:30]
    )


def play(out, report, name, step, sims, model, live):
    tag = f"{name}-{step}-{sims}"
    if tag in report["games"]:
        return
    net = line_model.mixed(model)
    if sims:
        net = search.outcome_model(net, utility=line_actor.UTILITY)

    def progress(_, turn, done, count):
        live(
            "Evaluating",
            model=name,
            step=step,
            simulations=sims,
            turn=turn,
            games=done,
            total=count,
        )

    progress(sims, 0, 0, GAMES)
    begin = time.monotonic()
    games = ev.play(net, sims, GAMES, progress, seed=PANEL)
    row = ev.summary(games) | {
        "under400": int((games[:, 1] < 400).sum()),
        "seconds": time.monotonic() - begin,
    }
    np.save(out / f"{tag}.npy", games)
    if name == "base":
        large = np.load(out / f"large-{step}-{sims}.npy", allow_pickle=False)
        row["large_minus_base"] = efficiency_trial.paired(large, games)
    report["games"][tag] = row
    ev.save(out / "report.json", report)
    print(tag, row, flush=True)


def run(root, out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    states = {
        k: scale.initial(line_model.initialize(SEED, **v)) for k, v in MODELS.items()
    }
    settings = {
        "models": MODELS,
        "parameters": {
            k: sum(x.size for x in jax.tree.leaves(s[0])) for k, s in states.items()
        },
        "seed": SEED,
        "panel": PANEL,
        "games": GAMES,
        "steps": list(STEPS),
        "first": FIRST,
        "last": LAST,
        "digest": MANIFEST,
        "batch": scale.BATCH,
        "score_weight": line_train.WEIGHT,
        "ema": scale.EMA,
        "precision": "bf16",
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
    }
    print(settings, flush=True)

    def live(phase, **data):
        ev.save(out / "live.json", dict(phase=phase, time=time.time(), **data))

    report_path = out / "report.json"
    report = (
        v1.read(report_path)
        if report_path.exists()
        else {
            "settings": settings,
            "checkpoints": {},
            "games": {},
            "curves": {k: [] for k in states},
        }
    )
    if report["settings"] != settings:
        raise ValueError("incompatible study")
    (boards, other), count, train, held = replay(root, live)
    report.update(positions=count, held_positions=len(held))
    samples = probes(held)
    ev.save(report_path, report)
    print("Verified positions", count, len(held), flush=True)
    key = jax.random.key(SEED + 1)
    for target in STEPS:
        for name in MODELS:
            tag = f"{name}-{target}"
            dest = out / f"{tag}.npz"
            if tag in report["checkpoints"]:
                states[name] = trial.restore(dest, states[name])
                if int(states[name][-1]) != target:
                    raise ValueError("incorrect optimizer age")
                play(out, report, name, target, 0, states[name][3], live)
                continue
            state = states[name]
            curve = report["curves"][name]
            del curve[int(state[-1]) // scale.INTERVAL :]
            seconds = curve[-1]["seconds"] if curve else 0.0
            for step in range(
                int(state[-1]) + scale.INTERVAL, target + 1, scale.INTERVAL
            ):
                live(
                    "Training",
                    model=name,
                    step=step - scale.INTERVAL,
                    target=target,
                    seconds=seconds,
                    loss=curve[-1]["loss"] if curve else None,
                )
                start = time.monotonic()
                state, stats = scale.block(
                    state,
                    boards,
                    other,
                    key,
                    bf16=True,
                    valid_rows=np.int32(count),
                    score_weight=np.float32(line_train.WEIGHT),
                )
                stats = np.asarray(stats)
                seconds += time.monotonic() - start
                if not np.isfinite(stats).all() or int(state[-1]) != step:
                    raise FloatingPointError(tag)
                point = {
                    "step": step,
                    "seconds": seconds,
                    "loss": float(stats[:, 0].mean()),
                    "norm": float(stats[:, 1].mean()),
                    "lr": float(stats[-1, 2]),
                    "clipped": float(np.mean(stats[:, 1] > 1)),
                }
                curve.append(point)
                if step % 8000 == 0 or step == 1000:
                    point["valid"] = evaluate(state[3], samples["overall"][:16384])
                    ev.save(report_path, report)
                    print(name, point, flush=True)
            states[name] = state
            trial.save(dest, state)
            live("Measuring loss", model=name, step=target)
            report["checkpoints"][tag] = dict(
                seconds=seconds,
                train=evaluate(state[3], train[:65536]),
                **{k: evaluate(state[3], v) for k, v in samples.items()},
            )
            ev.save(report_path, report)
            play(out, report, name, target, 0, state[3], live)

    # Search is a separate frozen evaluation. Never feed the games into training.
    for name in MODELS:
        play(out, report, name, STEPS[-1], 256, states[name][3], live)
    live("Completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.out)
