"""Evaluate earlier survival heads on one common, later self-play dataset."""

import csv
from pathlib import Path

import jax
import numpy as np
from control import forced
from scripts.jax_zero import network


@jax.jit
def forward(w, x):
    return network.forward(w, x)[1][:, 7]


def evaluate(root, start, stop, gens):
    pools = []
    end = []
    length = []
    for g in range(start, stop + 1):
        a = np.memmap(
            root / f"gen-{g:04}" / "self.bin", mode="r", offset=8, dtype="<f4"
        ).reshape(-1, 34)
        e = np.flatnonzero(a[:, 31] == 1)
        assert len(e) == 2048
        pools.append(a)
        end.append(a[e])
        length.append(np.diff(np.r_[-1, e]))
    ends = np.concatenate(end)
    lengths = np.concatenate(length)
    mask = np.concatenate(
        [
            np.asarray(jax.jit(jax.vmap(forced))(b[:, :26]))
            for b in np.split(ends, len(ends) // 2048)
        ]
    )
    cs = np.cumsum([len(x) for x in pools])
    indices = np.random.default_rng(128).integers(0, cs[-1], 65536)
    sample = np.concatenate(
        [
            a[indices[(indices >= lo) & (indices < hi)] - lo]
            for a, lo, hi in zip(pools, [0, *cs[:-1]], cs, strict=True)
        ]
    )
    x = np.concatenate([sample, ends])
    y = ((sample[:, 31] > 50) | (sample[:, 30] == 15)).astype(float)
    print(
        "replay size",
        cs[-1],
        "sample survival",
        y.mean(),
        "forced",
        mask.sum(),
        flush=True,
    )
    with open(f"trend-{start}.csv", "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "gen",
                "target_rate",
                "predicted_rate",
                "bce",
                "brier",
                "forced_mean",
                "forced_median",
                "early_forced_median",
                "long_forced_median",
            ]
        )
        for g in gens:
            assert g < start
            w, _ = network.load(root / f"gen-{g:04}" / "model.npz")
            logits = np.concatenate(
                [np.array(forward(w, b[:, :26])) for b in np.split(x, len(x) // 2048)]
            ).astype(float)
            p = 1 / (1 + np.exp(-logits))
            last = p[len(sample) :]
            p = p[: len(sample)]
            loss = np.logaddexp(0, logits[: len(sample)]) - y * logits[: len(sample)]
            metrics = [
                y.mean(),
                p.mean(),
                loss.mean(),
                np.mean((p - y) ** 2),
                last[mask].mean(),
                np.median(last[mask]),
                np.median(last[mask & (lengths < 500)]),
                np.median(last[mask & (lengths >= 1000)]),
            ]
            out.writerow([g, *metrics])
            print(g, np.round(metrics, 5), flush=True)


if __name__ == "__main__":
    evaluate(Path("cnn-134k"), 137, 140, [1, 25, 45, 65, 85, 105, 119, 128, 136])
