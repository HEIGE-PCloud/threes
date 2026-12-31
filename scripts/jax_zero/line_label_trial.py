"""Isolate the policy labels on the random Gen 31 correction panel."""

import argparse
from functools import partial
from pathlib import Path

import jax
import numpy as np

from . import (
    architecture_trial,
    efficiency,
    line_actor,
    line_model,
    search,
    v1,
    v1_eval,
)
from . import line_correction_trial as fit
from . import line_corrections as data
from . import scale_trial as scale

FRESH = 39173141
COUNT = 4096
STEPS = 1000


def replay_keys(ids, turns):
    # Same search stream as rollout.advance. Game draws use the other split.
    def key(i, t):
        return jax.random.split(jax.random.fold_in(jax.random.key(i), t + 1))[0]

    return jax.vmap(key)(ids, turns)


@partial(jax.jit, static_argnames=("noise",))
def relabel(net, state, ids, noise):
    keys = replay_keys(ids, state.moves)
    return search.search(net, state, keys, 256, 0.995, noise).policy


def original(root, generation, folder, out):
    # Recover exactly the uniform panel before overwriting the policy columns.
    group, x, t, ids = next(data.candidates(root, generation, out))
    if group != "train":
        raise ValueError(group)
    n = data.SIZES["train"]
    x, t, ids = x[:n].copy(), t[:n].copy(), ids[:n].copy()
    with np.load(folder / "train.npz") as a:
        for name, actual in (("deal", ids), ("turn", t)):
            np.testing.assert_array_equal(a[name], actual)
        for cols in (slice(None, 26), slice(30, None)):
            np.testing.assert_array_equal(a["rows"][:, cols], x[:, cols])
    return x, t, ids


def policies(model, rows, turns, ids, out):
    net = line_actor.model(model, 6)
    labels = {"replay": rows[:, 26:30].copy()}
    for noise, name in [(True, "refreshed"), (False, "clean")]:
        parts = []
        for start in range(0, len(rows), data.BATCH):
            ix = np.minimum(start + np.arange(data.BATCH), len(rows) - 1)
            state = efficiency.decode(rows[ix], turns[ix])
            p = np.asarray(relabel(net, state, ids[ix].astype("u4"), noise))
            parts.append(p[: len(rows) - start])
            data.progress(out, "Searching", arm=name, start=start)
        labels[name] = np.concatenate(parts)
    for p in labels.values():
        if not np.all(p.sum(1) == 1) or np.any(p < 0) or np.any(p[rows[:, 22:26] < 0]):
            raise ValueError("bad policy")
    return labels


def run(root, folder, control, out):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    if v1.read(root / "live.json")["phase"] != "Stopped":
        raise ValueError("expected stopped trainer")
    source = v1.read(folder / "data.json")
    ref = v1.read(control / "report.json")
    if source.get("sampling") != "uniform" or source != ref["settings"]["source"]:
        raise ValueError("expected matching uniform control")
    gen = source["generation"]
    base = data.checkpoint(root, gen)
    if v1.digest(v1.folder(root, gen) / "model.npz") != source["model"]:
        raise ValueError("wrong checkpoint")
    panels = fit.load_panels(folder, source)
    path = control / f"control-{STEPS}.npz"
    if v1.digest(path) != ref["checkpoints"][f"control-{STEPS}"]["sha256"]:
        raise ValueError("bad reference weights")
    pair = architecture_trial.restore(path, scale.initial(base))[3]
    rows, turns, ids = original(root, gen, folder, out)
    labels = policies(base, rows, turns, ids, out)
    np.savez(out / "labels.npz", **labels)
    report = {
        "source": source,
        "steps": STEPS,
        "fresh_seed": FRESH,
        "fresh_games": COUNT,
        "hashes": {"labels.npz": v1.digest(out / "labels.npz")},
        "results": {},
    }

    def evaluate(name, model):
        data.progress(out, "Greedy validation", arm=name)
        entry = fit.evaluate(model, panels, out, name)
        for tag, seed, count in [
            ("validation", v1_eval.SEED, fit.GAMES),
            ("fresh", FRESH, COUNT),
        ]:
            games = v1_eval.play(
                line_model.mixed(model), 0, count, lambda *_: None, seed=seed
            )
            if tag == "validation" and name in ("start", "pair"):
                known = "start" if name == "start" else f"control-{STEPS}"
                np.testing.assert_array_equal(
                    games, np.load(control / f"{known}-games.npy")
                )
            target = out / f"{name}-{tag}.npy"
            np.save(target, games)
            report["hashes"][target.name] = v1.digest(target)
            entry[tag] = v1_eval.summary(games)
        report["results"][name] = entry
        v1.save(out / "report.json", report)
        print(
            name,
            entry["validation"]["mean_score"],
            entry["fresh"]["mean_score"],
            flush=True,
        )

    evaluate("start", base)
    evaluate("pair", pair)
    for name, policy in labels.items():
        data.progress(out, "Training", arm=name)
        state = scale.initial(base)
        rows[:, 26:30] = policy
        boards, other = jax.device_put((rows[:, :16].astype("u1"), rows[:, 16:]))
        for _ in range(0, STEPS, fit.INTERVAL):
            state, stats = fit.update(state, boards, other, False)
            if not np.isfinite(np.asarray(stats)).all():
                raise FloatingPointError(name)
        if int(state[-1]) != STEPS:
            raise ValueError("wrong optimizer step")
        target = out / f"{name}.npz"
        architecture_trial.save(target, state[3])
        report["hashes"][target.name] = v1.digest(target)
        evaluate(name, state[3])
    data.progress(out, "Complete", updates=STEPS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "data", "control", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    run(a.run, a.data, a.control, a.out)
