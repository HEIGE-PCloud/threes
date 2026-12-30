"""Small paired replay ablation. All adapted weights remain in memory."""

import csv
from pathlib import Path

import jax
import numpy as np
from control import forced
from scripts.jax_zero import learn, network
from tactical import Tactical


def read_pair(root, start):
    return np.concatenate(
        [learn.read(root / f"gen-{g:04}" / "self.bin") for g in [start, start + 1]]
    )


@jax.jit
def evaluate(w, x):
    _, y = network.forward(w, x)
    return (
        y[:, 7],
        jax.nn.softmax(y[:, 8:33]) @ network.SUPPORT,
        *learn.loss_terms(w, x)[:2],
    )


def metrics(w, rows, n, early):
    result = [jax.device_get(evaluate(w, b)) for b in np.split(rows, len(rows) // 2048)]
    logit, value, policy, gain = [
        np.concatenate(a)[: n + len(early)].astype(float)
        for a in zip(*result, strict=True)
    ]
    pred = 1 / (1 + np.exp(-logit))
    label = (rows[:n, 31] > 50) | (rows[:n, 30] == 15)
    loss = np.logaddexp(0, logit[:n]) - label * logit[:n]
    assert len(early) == len(pred) - n

    # Count pairs ordered correctly. Penalize ties by half.
    def auc(k):
        neg = np.sort(pred[:n][~label & k])
        pos = pred[:n][label & k]
        return (
            np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
        ).mean() / (2 * len(neg))

    crowded = (rows[:n, :16] == 0).sum(1) <= 1
    return [
        loss.mean(),
        pred[:n].mean(),
        auc(np.ones(n, bool)),
        auc(crowded),
        policy[:n].mean(),
        gain[:n].mean(),
        np.median(pred[n:]),
        np.median(pred[n:][early]),
        np.median(value[n:]),
        np.median(value[n:][early]),
    ]


if __name__ == "__main__":
    assert jax.default_backend() == "gpu"
    root = Path("cnn-134k")
    train = read_pair(root, 137)
    pool = read_pair(root, 139)
    end = np.flatnonzero(pool[:, 31] == 1)
    assert len(end) == 4096
    mask = np.asarray(jax.jit(jax.vmap(forced))(pool[end, :26]))
    early = np.diff(np.r_[-1, end])[mask] < 500
    n = 65536
    sample = pool[np.random.default_rng(129).integers(len(pool), size=n)]
    test = np.concatenate([sample, pool[end[mask]]])
    test = np.pad(test, ((0, -len(test) % 2048), (0, 0)), mode="edge")
    w, _ = network.load(Path("model.npz"))

    probe = Tactical()

    def score(weights):
        return metrics(weights, test, n, early) + probe.test(weights)

    print(
        "train",
        len(train),
        "test",
        len(pool),
        "forced",
        sum(mask),
        "early",
        sum(early),
        "sample survival",
        np.mean((sample[:, 31] > 50) | (sample[:, 30] == 15)),
        flush=True,
    )
    with open("sampling-search.csv", "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "seed,arm,survival_bce,mean_survival,auc,crowded_auc,policy_ce,gain_ce,forced_survival,early_forced_survival,forced_gain,early_forced_gain,changed,risky,fixed,added,original_risky_retained".split(
                ","
            )
        )

        def emit(seed, name, params):
            row = [seed, name, *score(params)]
            out.writerow(row)
            f.flush()
            print(*row, flush=True)

        emit(0, "frozen", w)
        tail = train[train[:, 31] <= 4]
        for seed in [128, 129]:
            rng = np.random.default_rng(seed)
            rows = train[rng.integers(len(train), size=524288)]
            for name in ["uniform", "last4"]:
                if name == "last4":
                    rows = rows.copy()
                    rows[::16] = tail[rng.integers(len(tail), size=len(rows) // 16)]
                params, _ = learn.train(
                    w, (jax.device_put(rows),), jax.random.key(seed), 0.0001, 1024, 1024
                )
                emit(seed, name, params)
