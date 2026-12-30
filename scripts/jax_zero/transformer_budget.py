"""Extend one Transformer and simulate one replay refresh on the GPU."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from . import architecture_eval as ev
from . import architecture_trial as trial
from . import attention, budget, scale_extend
from . import scale_trial as scale

NAME = "transformer-268k"
SEED = 402
MILESTONES = (96000, 144000, 192000, 288000, 384000)
BUDGETS = (6000, 12000, 24000, 48000)
DRAWS = (1701, 1702, 1703)
PANELS = {"validation": (30000000, 512), "test": (581000000, 2048)}


def inputs(source, refresh):
    settings = json.loads((source / "settings.json").read_text())
    if (settings["discount"], settings["simulations"], settings["games"]) != (
        0.995,
        256,
        2048,
    ):
        raise ValueError("unexpected replay")
    pools = budget.collections(source, 376, 399, 2048)
    if any((p[:, 31] == 1).sum() != 2048 for p in pools):
        raise ValueError("incomplete games")
    window = pools[int(refresh) : 20 + int(refresh)]
    n = sum(map(len, window))
    boards, other = budget.pack(window, n)

    # Identical validation rows across all fits. The last two generations
    # are never used for choosing the parent checkpoint.
    def probe(x, seed):
        indices = np.random.default_rng(seed).choice(
            len(x), scale.SAMPLES, replace=False
        )
        return x[indices]

    idx = np.random.default_rng(331).choice(n, scale.SAMPLES, replace=False)
    train = np.concatenate([boards[idx], other[idx]], axis=1)
    valid = probe(pools[21], 397)
    test = probe(np.concatenate(pools[22:]), 398)
    probes = np.concatenate([valid, train]).reshape(-1, 1024, 34)
    print(
        "window",
        376 + refresh,
        395 + refresh,
        n,
        "incoming",
        len(pools[20]),
        flush=True,
    )
    return jax.device_put(((boards, other, probes), test.reshape(-1, 1024, 34)))


def evaluate(out, state, inputs, test, audit):
    ema = state[3]
    model = attention.mixed(ema)
    x = np.asarray(budget.evaluate(ema, inputs[2])).reshape(2, scale.SAMPLES, 5)
    y = np.asarray(budget.evaluate(ema, test)).reshape(-1, 5)
    scores = {"step": int(state[-1])}
    for tag, data in (("valid", x[0]), ("train", x[1]), ("held", y)):
        scores[tag] = dict(
            zip(trial.TERMS, data.mean(0, dtype=np.float64).tolist(), strict=True)
        )
    games = ev.play(model, PANELS)
    for tag, (start, size) in PANELS.items():
        sub = games[(games[:, 0] >= start) & (games[:, 0] < start + size)]
        np.testing.assert_array_equal(sub[:, 0], np.arange(start, start + size))
        scores[tag] = ev.table(sub)
    np.savetxt(
        out / "games.csv",
        games,
        fmt="%d",
        delimiter=",",
        header="seed,moves,score,rank",
        comments="",
    )
    scores["search"] = ev.tactical_search(model, *audit)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False))
    print(
        out,
        "validation",
        scores["valid"]["total"],
        "held",
        scores["held"]["total"],
        "gameplay",
        scores["test"],
        "risk",
        scores["search"]["moves"],
        flush=True,
    )
    return scores


def choose(records):
    return min(
        records,
        key=lambda t: (
            records[t]["valid"]["total"],
            -records[t]["validation"]["mean"],
            t,
        ),
    )


def stage(out, state, draw, end, data, audit):
    out.mkdir(parents=True, exist_ok=False)
    inputs, test = data
    if int(state[-1]) < end:
        state = scale.fit(out, NAME, draw, inputs, state=state, until=end, bf16=True)
    if int(state[-1]) != end:
        raise ValueError("optimizer age")
    return state, evaluate(out, state, inputs, test, audit)


def run(a):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    root = a.output
    root.mkdir(parents=True, exist_ok=False)
    parent = a.reference / "96000" / f"run{SEED}"
    state, sha = scale_extend.resume(parent, NAME, SEED, MILESTONES[0])
    audit = ev.audit_data(a.source)
    data = inputs(a.source, False)
    meta = json.loads((parent / "trial.json").read_text())
    if meta["train"] != [376, 395] or meta["train_rows"] != len(data[0][0]):
        raise ValueError("parent replay")
    cfg = {
        "parent_sha256": sha,
        "seed": SEED,
        "draws": DRAWS,
        "train": [376, 395],
        "refresh": [377, 396],
        "valid": 397,
        "held": [398, 399],
        "batch": scale.BATCH,
        "ema": scale.EMA,
        "lr": float(scale.rate(96000)),
        "panels": PANELS,
        "precision": "bf16",
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    scores = {}
    for end in MILESTONES:
        out = root / "init" / str(end)
        state, scores[end] = stage(out, state, SEED, end, data, audit)
    best = choose(scores)
    path = (
        parent if best == MILESTONES[0] else root / "init" / str(best)
    ) / f"{NAME}-state-{best}.npz"
    initial = trial.restore(path, state)
    selection = {"step": best, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    print("picked", selection, flush=True)
    (root / "selection.json").write_text(json.dumps(selection, indent=2))
    del data
    data = inputs(a.source, True)
    for draw in DRAWS:
        state = initial
        for updates in BUDGETS:
            out = root / "refresh" / str(draw) / str(updates)
            state, _ = stage(out, state, draw, best + updates, data, audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "reference", "output"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
