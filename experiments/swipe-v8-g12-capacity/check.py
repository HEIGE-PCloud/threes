"""Verify an archived capacity study and print the paired model comparison."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(folder, name, record, spec):
    path = folder / f"{name}.npy"
    g = record["games"]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == g["sha256"], path)
    rows = np.load(path, allow_pickle=False)
    require(rows.shape == (spec["games"], 4), name)
    ids, moves, score, rank = rows.T
    np.testing.assert_array_equal(ids, spec["seed"] + np.arange(len(rows)))
    require(np.all(moves > 0) and np.all(rank <= 15), name)
    require(int(moves.sum()) == g["positions"], name)
    require(float(score.mean()) == g["mean_score"], name)
    require(float(np.median(score)) == g["median_score"], name)
    require(int((moves < 200).sum()) == g["early"], name)
    require(int((rank == 15).sum()) == g["wins"], name)
    np.testing.assert_array_equal(
        g["reached"], [(rank >= i).sum() for i in range(12, 16)]
    )
    if name != "original":
        path = folder / f"{name}-ema.npz"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == record["model"], path)
        with np.load(path, allow_pickle=False) as f:
            require(sum(x.size for x in f.values()) == record["parameters"], path)
            require(all(np.isfinite(x).all() for x in f.values()), path)
    return np.stack(
        (score, 100 * (moves < 200), 100 * (rank >= 14), 100 * (rank == 15)), axis=1
    )


def check(folder):
    report = json.loads((folder / "report.json").read_text())
    spec = report["settings"]
    results = report["results"]
    require(set(results) == {"original", *spec["arms"]}, "incomplete study")
    require(spec["simulations"] == 0 and spec["games"] == 8192, "unexpected evaluation")
    require(spec["updates"] == 6000 and spec["batch"] == 2048, "unexpected budget")
    data = {k: read(folder, k, v, spec) for k, v in results.items()}
    # Seven preplanned comparisons to the equally trained 1M control.
    z = NormalDist().inv_cdf(1 - 0.025 / (len(spec["arms"]) - 1))
    print(
        "arm           mean  early  6144  wins   train KL  held KL    change vs base [family 95%]"
    )
    for name, row in results.items():
        g = row["games"]
        x = data[name]
        end = row
        if name != "original":
            curve = report["curves"][name]
            require([v["step"] for v in curve] == list(range(1000, 6001, 1000)), name)
            end = curve[-1]
            refs = ["original"] if name == "base" else ["original", "base"]
            for ref in refs:
                delta = x - data[ref]
                m = delta.mean(0)
                half = 1.96 * delta.std(0, ddof=1) / np.sqrt(len(delta))
                for i, key in enumerate(
                    ("score", "early_percent", "6144_percent", "win_percent")
                ):
                    np.testing.assert_allclose(
                        g["vs_" + ref][key], [m[i], m[i] - half[i], m[i] + half[i]]
                    )
        delta = x[:, 0] - data["base"][:, 0]
        mean = delta.mean()
        half = z * delta.std(ddof=1) / np.sqrt(len(delta))
        comparison = (
            ""
            if name in ("original", "base")
            else f"{mean:+8.0f} [{mean - half:+.0f}, {mean + half:+.0f}]"
        )
        print(
            f"{name:10s} {x[:, 0].mean():7.0f} {x[:, 1].mean():6.2f} {x[:, 2].mean():5.2f} {g['wins']:5d}  "
            f"{end['train']['kl']:.6f}  {end['held']['kl']:.6f}  {comparison}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    check(parser.parse_args().results)
