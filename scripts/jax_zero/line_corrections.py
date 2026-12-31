"""Build one fixed policy-correction dataset from a stopped Swipe-Line run."""

import argparse
import time
from pathlib import Path

import jax
import numpy as np

from . import (
    architecture_trial,
    efficiency,
    line_actor,
    line_model,
    line_online,
    line_train,
    search,
    v1,
    v1_stream,
)

SEED = 812736
BATCH = 8192
SIZES = {"train": 100_000, "held": 16_384, "regular": 16_384}


def checked(folder, name):
    path = folder / name
    if v1.read(folder / "hashes.json")[name] != v1.digest(path):
        raise ValueError(f"checksum failed for {path}")
    return path


def checkpoint(root, generation):
    folder = v1.folder(root, generation)
    template = line_model.initialize(0, **line_online.MODEL)
    return architecture_trial.restore(checked(folder, "model.npz"), template)


def progress(out, phase, **kw):
    row = dict(phase=phase, time=time.time(), **kw)
    print(row, flush=True)
    v1.save(out / "live.json", row)


def sample(rows, episodes, size, rng):
    lengths = episodes[:, 1]
    edges = np.r_[0, lengths.cumsum()]
    if len(rows) != edges[-1]:
        raise ValueError("length mismatch")
    idx = rng.choice(len(rows), min(len(rows), size), replace=False)
    which = np.searchsorted(edges[1:], idx, side="right")
    turn = idx - edges[which]
    np.testing.assert_array_equal(rows[idx, 31], lengths[which] - turn)
    return rows[idx], turn, episodes[which, 0]


def candidates(root, generation, out):
    rng = np.random.default_rng(SEED)
    groups = {k: [] for k in SIZES}
    seen = set()
    for g in range(generation - 13, generation + 1):
        progress(out, "Sampling replay", generation=g)
        folder = v1.folder(root, g)
        ep = np.load(checked(folder, "episodes.npy"))
        with v1_stream.compressed(checked(folder, "replay.zst"), False) as stream:
            train, held = v1_stream.get(stream), v1_stream.get(stream)
        line_train.check_group(folder, g, train, held, seen, line_online.SEED)
        if g <= generation - 12:
            groups["regular"].append(sample(held, ep[ep[:, 6] == 1], BATCH, rng))
        else:
            groups["train"].append(sample(train, ep[ep[:, 6] == 0], 160000, rng))
            groups["held"].append(sample(held, ep[ep[:, 6] == 1], len(held), rng))
        del train, held
    for name, parts in groups.items():
        x, t, ids = [np.concatenate(a) for a in zip(*parts)]
        order = rng.permutation(len(x))
        yield name, x[order], t[order], ids[order]


@jax.jit
def evaluate(w, states, keys):
    result = search.search(w, states, keys, 256, 0.995, False)
    prior = search.evaluate(w, states)[1].prior
    return result.observation, prior, result.policy, result.action


def confirmed(raw, p1, p2, a1, a2):
    # Require unique top visit counts for an unambiguous label and metric.
    return (
        (a1 == a2)
        & (a1 != (3 - raw[:, ::-1].argmax(1)))
        & ((p1 == p1.max(1, keepdims=True)).sum(1) == 1)
        & ((p2 == p2.max(1, keepdims=True)).sum(1) == 1)
    )


def collect(net, group, rows, turn, ids, out, *, uniform=False):
    size = SIZES[group]
    unfiltered = group == "regular" or (uniform and group == "train")
    key = jax.random.fold_in(jax.random.key(SEED + 1), list(SIZES).index(group))

    def run(ix, seq):
        pad = np.pad(ix, (0, BATCH - len(ix)), mode="edge")
        state = efficiency.decode(rows[pad], turn[pad])
        keys = jax.random.split(jax.random.fold_in(key, seq), BATCH)
        obs, p, y, a = jax.device_get(evaluate(net, state, keys))
        np.testing.assert_allclose(obs, rows[pad, :26], rtol=0, atol=2e-6)
        if not np.all(y.sum(1) == 1) or np.any(y[obs[:, 22:26] < 0]):
            raise ValueError("invalid search policy")
        return p[: len(ix)], y[: len(ix)], a[: len(ix)]

    kept = []
    pending = []
    n = 0
    confirm_id = 0
    for block, start in enumerate(range(0, len(rows), BATCH)):
        index = np.arange(start, min(start + BATCH, len(rows)))
        p, y, a = run(index, block * 2)
        pick = (
            np.ones(len(index), bool) if unfiltered else a != (3 - p[:, ::-1].argmax(1))
        )
        pending.append(np.column_stack((index[pick], a[pick], y[pick])))
        if sum(map(len, pending)) < BATCH and start + BATCH < len(rows):
            continue
        pool = np.concatenate(pending)
        while len(pool) >= BATCH or (start + BATCH >= len(rows) and len(pool)):
            sub, pool = pool[:BATCH], pool[BATCH:]
            i = sub[:, 0].astype(int)
            prior, y2, a2 = run(i, 2 * confirm_id + 1)
            confirm_id += 1
            y1 = sub[:, 2:].astype("f")
            ok = confirmed(prior, y1, y2, sub[:, 1], a2)
            if unfiltered:
                ok[:] = True
            kept.append((i[ok], prior[ok], (y1[ok] + y2[ok]) * 0.5))
            n += int(ok.sum())
        pending = [pool]
        progress(
            out,
            "Searching",
            panel=group,
            examined=start + len(index),
            accepted=n,
            target=size,
        )
        if n >= size:
            break
    if n < size:
        raise RuntimeError(f"insufficient {group} examples: {n}/{size}")
    ix, prior, policy = [np.concatenate(v)[:size] for v in zip(*kept)]
    data = rows[ix].copy()
    data[:, 26:30] = policy
    return {"rows": data, "prior": prior, "deal": ids[ix], "turn": turn[ix]}


def prepare(root, generation, out, *, uniform=False):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    if (
        v1.read(root / "progress.json")["latest"] != generation
        or v1.read(root / "live.json")["phase"] != "Stopped"
    ):
        raise ValueError("expected the paused trainer's latest checkpoint")
    out.mkdir(exist_ok=True, parents=True)
    cfg = v1.read(root / "settings.json")
    if cfg["architecture"] != "swipe-line-v4" or cfg["actor"] != line_actor.settings(
        "baseline", 6
    ):
        raise ValueError("unexpected teacher")
    model = checkpoint(root, generation)
    meta = {
        "generation": generation,
        "model": v1.digest(v1.folder(root, generation) / "model.npz"),
        "sizes": SIZES,
        "seed": SEED,
        "simulations": 256,
        "searches": 2,
    }
    if uniform:
        meta["sampling"] = "uniform"
    if (out / "source.json").exists() and v1.read(out / "source.json") != meta:
        raise ValueError("different dataset in this directory")
    v1.save(out / "source.json", meta)
    seen = set()
    net = line_actor.model(model, 6)
    for group, rows, turn, ids in candidates(root, generation, out):
        path = out / f"{group}.npz"
        if not path.exists():
            examples = collect(net, group, rows, turn, ids, out, uniform=uniform)
            tmp = out / f"{group}.tmp.npz"
            np.savez(tmp, **examples)
            tmp.replace(path)
        with np.load(path) as data:
            deals = set(data["deal"])
            if deals & seen or len(data["rows"]) != SIZES[group]:
                raise ValueError("overlap or missing examples")
            seen.update(deals)
    hashes = {name: v1.digest(out / f"{name}.npz") for name in SIZES}
    v1.save(out / "data.json", dict(**meta, hashes=hashes))
    progress(out, "Panels complete", generation=generation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("generation", type=int)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--uniform",
        action="store_true",
        help="Keep a random training sample including agreements",
    )
    args = p.parse_args()
    prepare(args.run, args.generation, args.out, uniform=args.uniform)
