"""Matched offline fit of verified search corrections, with no self-play."""

import argparse
import fcntl
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import line_corrections as data
from . import line_model, line_train, network, v1, v1_eval
from . import scale_trial as scale

ARMS = ("control", "attention", "independent", "recurrent")
MILESTONES = (250, 1000, 3000, 6000, 12000)
INTERVAL = 250
GAMES = 2048


def variant(base, name):
    if name == "attention":
        return {**base, "pool_query": jnp.zeros(96)}
    if name == "recurrent":
        return {**base, "repeat_gate": jnp.zeros_like(base["norm"][0])}
    if name not in ARMS:
        raise ValueError(name)
    return base


def update(state, boards, other, independent):
    # Under independent trunks the value loss has no path to the policy.
    # Omit the disconnected value fit. No search uses these students.
    return scale.block(
        state,
        boards,
        other,
        jax.random.key(data.SEED + 10),
        steps=INTERVAL,
        bf16=True,
        online=True,
        initial_age=0,
        lr_scale=4.0,
        outcome="policy" if independent else None,
        score_weight=None if independent else line_train.WEIGHT,
    )


@jax.jit
def predict(model, x):
    return jax.nn.softmax(network.forward(line_model.mixed(model), x)[0])


def compare(prior, targets, now):
    def choose(p):
        return 3 - p[:, ::-1].argmax(-1)

    pick = choose(targets)
    i = np.arange(len(pick))
    hard = prior.max(1) - prior[i, pick] >= 0.15
    match = pick == choose(now)
    kl = (
        targets * (np.log(np.maximum(targets, 1e-30)) - np.log(np.maximum(now, 1e-30)))
    ).sum(1)
    return {
        "kl": float(kl.mean(dtype=np.float64)),
        "agreement": float(match.mean()),
        "probability": float(now[i, pick].mean()),
        "high_margin": int(hard.sum()),
        "high_margin_agreement": float(match[hard].mean()) if hard.any() else None,
        "high_margin_probability": float(now[i, pick][hard].mean())
        if hard.any()
        else None,
        "changed": float((choose(prior) != choose(now)).mean()),
    }


def evaluate(w, panels, out, tag):
    result = {}
    predictions = {}
    for name, (rows, prior) in panels.items():
        n = len(rows)
        padded = np.pad(rows[:, :26], ((0, -n % 4096), (0, 0)), mode="edge")
        p = np.concatenate(
            [np.asarray(predict(w, x)) for x in padded.reshape(-1, 4096, 26)]
        )[:n]
        if not np.isfinite(p).all() or np.any(p[rows[:, 22:26] < 0]):
            raise FloatingPointError(name)
        predictions[name] = p
        result[name] = compare(prior, rows[:, 26:30], p)
    np.savez(out / (tag + "-pred.npz"), **predictions)
    return result


def load_panels(path, source):
    panels = {}
    deals = set()
    for k, size in data.SIZES.items():
        file = path / f"{k}.npz"
        if v1.digest(file) != source["hashes"][k]:
            raise ValueError(file)
        with np.load(file) as f:
            x, p, ids = f["rows"], f["prior"], f["deal"]
            if (
                x.shape != (size, 34)
                or p.shape != (size, 4)
                or len(ids) != size
                or deals.intersection(ids)
            ):
                raise ValueError("bad panel")
            deals.update(ids)
        panels[k] = (x, p)
    return panels


def play(w, out, tag):
    games = v1_eval.play(line_model.mixed(w), 0, GAMES, lambda *_: None)
    np.save(out / f"{tag}-games.npy", games)
    return v1_eval.summary(games)


def run(root, folder, out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    source = v1.read(folder / "data.json")
    arms = ("control",) if source.get("sampling") == "uniform" else ARMS
    gen = source["generation"]
    if v1.digest(v1.folder(root, gen) / "model.npz") != source["model"]:
        raise ValueError("teacher mismatch")
    base = data.checkpoint(root, gen)
    panels = load_panels(folder, source)
    rows = panels["train"][0]
    boards, other = jax.device_put((rows[:, :16].astype("u1"), rows[:, 16:]))
    settings = {
        "source": source,
        "updates": list(MILESTONES),
        "arms": list(arms),
        "batch": scale.BATCH,
        "lr_scale": 4.0,
        "ema": scale.EMA,
        "precision": "bf16",
        "seed": data.SEED + 10,
        "jax": jax.__version__,
        "validation_games": GAMES,
        "parameters": {
            name: sum(x.size for x in jax.tree.leaves(variant(base, name)))
            for name in arms
        },
    }
    dest = out / "report.json"
    report = (
        v1.read(dest) if dest.exists() else {"settings": settings, "checkpoints": {}}
    )
    if report["settings"] != settings:
        raise ValueError("different run")
    results = report["checkpoints"]
    if "start" not in results:
        data.progress(out, "Evaluating teacher", generation=gen)
        results["start"] = evaluate(base, panels, out, "start")
        results["start"]["validation"] = play(base, out, "start")
        np.testing.assert_array_equal(
            np.load(out / "start-games.npy"),
            np.load(data.checked(v1.folder(root, gen), "validation.npy")),
        )
        v1.save(dest, report)
    states = {}
    for name in arms:
        w = variant(base, name)
        check = panels["held"][0][:4096, :26]
        np.testing.assert_allclose(
            predict(w, check), predict(base, check), rtol=0, atol=1e-6
        )
        states[name] = scale.initial(w)
    for step in MILESTONES:
        for name in arms:
            tag = f"{name}-{step}"
            path = out / f"{tag}.npz"
            state = states[name]
            if tag in results:
                if v1.digest(path) != results[tag]["sha256"]:
                    raise ValueError("corrupt state")
                states[name] = trial.restore(path, state)
                continue
            start = int(state[-1])
            begin = time.monotonic()
            for u in range(start, step, INTERVAL):
                data.progress(out, "Training", arm=name, updates=u, target=step)
                state, stats = update(state, boards, other, name == "independent")
                stats = np.asarray(stats)
                if not np.isfinite(stats).all() or int(state[-1]) != u + INTERVAL:
                    raise FloatingPointError(tag)
            seconds = time.monotonic() - begin
            data.progress(out, "Measuring generalization", arm=name, updates=step)
            # Raw weights show fitting speed. EMA is the published policy.
            raw = evaluate(state[0], panels, out, tag + "-raw")
            entry = evaluate(state[3], panels, out, tag)
            entry.update(
                raw=raw,
                seconds=seconds,
                from_step=start,
                last_loss=float(stats[:, 0].mean()),
            )
            if step in (1000, 6000, 12000):
                data.progress(out, "Greedy validation", arm=name, updates=step)
                entry["validation"] = play(state[3], out, tag)
            trial.save(path, state)
            entry["sha256"] = v1.digest(path)
            results[tag] = entry
            v1.save(dest, report)
            print(tag, entry["train"], entry["held"], flush=True)
            states[name] = state
    data.progress(out, "Complete", updates=MILESTONES[-1], models=len(arms))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "data", "output"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.run, a.data, a.output)
