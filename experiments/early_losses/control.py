"""Check one-turn forced losses on later training games outside Gen 128's replay."""

import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scripts.jax_zero import game, network


def forced(row):
    board = row[:16].astype(jnp.int32)
    top = row[16].astype(jnp.int32) + 1

    def no_escape(d):
        after, changed = game.swipe(board, d)

        def lane(l):
            def dies(k):
                b = after.at[jnp.asarray(game.LINES)[d, l, 3]].set(top - k)
                return game.terminal(b) & (b.max() != 15)

            return (~changed[l]) | (
                (jnp.arange(3) >= jnp.clip(top - 3, 1, 3))
                | jax.vmap(dies)(jnp.arange(3))
            ).all()

        return jax.vmap(lane)(jnp.arange(4)).all()

    return jax.vmap(no_escape)(jnp.arange(4)).all()


@jax.jit
def eval_rows(w, rows):
    _, y = network.forward(w, rows)
    return (
        jax.vmap(forced)(rows),
        jax.nn.sigmoid(y[:, 7]),
        jax.nn.softmax(y[:, 8:33]) @ jnp.asarray(network.SUPPORT),
        jax.vmap(game.score)(rows[:, :16].astype("i")),
    )


def evaluate(w, rows):
    outs = []
    for j in range(0, len(rows), 1024):
        outs.append(jax.device_get(eval_rows(w, rows[j : j + 1024, :26])))
    return [np.concatenate(v) for v in zip(*outs, strict=True)]


if __name__ == "__main__":
    root = Path("cnn-134k")
    w, _ = network.load(root / "gen-0128/model.npz")
    group = []
    for g in range(137, 141):
        path = root / f"gen-{g:04}"
        a = np.memmap(path / "self.bin", mode="r", dtype="<f4", offset=8).reshape(
            -1, 34
        )
        e = np.flatnonzero(a[:, 31] == 1)
        assert len(e) == 2048
        length = np.diff(np.r_[-1, e])
        ids = np.load(path / "episodes.npy")[:, 0]
        group.append((a[e].copy(), length, ids))
    rows, length, ids = [np.concatenate(v) for v in zip(*group, strict=True)]
    assert len(set(ids.tolist())) == 8192
    f, h, v, points = evaluate(w, rows)
    actual = rows[:, 32] - points
    with open("control.csv", "w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "moves",
                "games",
                "forced",
                "median_survival",
                "mean_survival",
                "median_gain",
                "median_true_gain",
            ]
        )
        for label, by in [
            ("all", length > 0),
            ("under500", length < 500),
            ("500-999", (length >= 500) & (length < 1000)),
            ("1000+", length >= 1000),
        ]:
            m = f & by
            result = [
                label,
                int(by.sum()),
                int(m.sum()),
                float(np.median(h[m])),
                float(h[m].mean()),
                float(np.median(v[m])),
                float(np.median(actual[m])),
            ]
            writer.writerow(result)
            print(result, flush=True)
    a = np.load("positions.npz")
    last = a["left"] == 1
    risk = np.loadtxt("risk.csv", delimiter=",")
    risk = risk[np.lexsort((risk[:, 0], risk[:, 1]))][:, 3:7][last]
    f, h, v, points = evaluate(w, a["rows"][last])
    assert np.array_equal(f, np.where(risk < 0, 1.0, risk).min(1) > 0.999999)
    target = np.load("selected.npy")[a["lane"][last], 4]
    print(
        "original forced",
        int(f.sum()),
        "actual gain percentiles",
        np.percentile((target - points)[f], [0, 25, 50, 75, 100]),
    )
