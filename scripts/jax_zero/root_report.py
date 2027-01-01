"""Summarize only completed frozen trials. Pair differences by deal, never by finish time."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

METRICS = ("score", "early_percent", "6144_percent", "win_percent")


def load(folder):
    meta = json.loads((folder / "report.json").read_text())
    settings = meta["settings"]
    path = folder / "games.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["csv_sha256"]:
        raise ValueError(f"CSV checksum failed for {folder}")
    g = np.loadtxt(path, delimiter=",", dtype=np.int64, skiprows=1, ndmin=2)
    n = settings["games"]
    if (
        len(g) != n
        or n < 2
        or settings["exploration_noise"]
        or settings["sample_moves"]
        or (g[:, 1] <= 0).any()
        or settings["generation"] != 12
    ):
        raise ValueError(f"expected completed, frozen Gen 12 games in {folder}")
    np.testing.assert_array_equal(g[:, 0], np.arange(n) + settings["seed"])
    np.testing.assert_array_equal(g[:, 4:] > 0, g[:, 3, None] >= np.arange(12, 16))
    np.testing.assert_equal(int(sum(g[:, 3] == 15)), meta["wins"])
    np.testing.assert_equal(g[:, 2].mean(), meta["mean_score"])
    metrics = np.stack(
        [g[:, 2], 100 * (g[:, 1] < 200), 100 * (g[:, 3] >= 14), 100 * (g[:, 3] == 15)],
        axis=1,
    )
    return settings, g[:, 0], metrics


def paired(a, b):
    delta = a - b
    if a.shape != b.shape or len(delta) < 2:
        raise ValueError("mismatched comparison")
    mean = delta.mean(0)
    half = 1.96 * delta.std(0, ddof=1) / np.sqrt(len(delta))
    return dict(
        zip(
            METRICS,
            np.stack([mean, mean - half, mean + half], axis=1).tolist(),
            strict=True,
        )
    )


def summarize(results):
    values = {}
    models = {}
    reference = None
    for path in sorted(results.glob("v*-g12-s*/report.json")):
        settings, ids, metrics = load(path.parent)
        v = settings["architecture"].split("-")[-1]
        method = settings.get("root_method", "baseline")
        suffix = "" if method == "baseline" else "-" + method
        label = f"{v}-g12-s{settings['simulations']}{suffix}"
        if (
            label != path.parent.name
            or models.setdefault(v, settings["sha256"]) != settings["sha256"]
        ):
            raise ValueError(f"unexpected checkpoint or label {path}")
        if reference is None:
            reference = ids
        np.testing.assert_array_equal(ids, reference)
        values[label] = metrics
    if not values:
        raise ValueError("no complete reports")
    pairs = [("v8-g12-s0", "v7-g12-s0"), ("v8-g12-s256", "v7-g12-s256")]
    pairs.extend((f"v{v}-g12-s256", f"v{v}-g12-s0") for v in (7, 8))
    for method, previous in (
        ("scaled", ""),
        ("full-tree", "-scaled"),
        ("halving", "-scaled"),
        ("stratified", "-halving"),
    ):
        for base in sorted({"", previous}):
            pairs.append(("v8-g12-s256-" + method, "v8-g12-s256" + base))
    return {
        "games": len(reference),
        "seed": int(reference[0]),
        "checkpoints": models,
        "means": {
            k: dict(zip(METRICS, x.mean(0).tolist(), strict=True))
            for k, x in values.items()
        },
        "paired_difference_and_approx_95pct_interval": {
            a + " minus " + b: paired(values[a], values[b])
            for a, b in pairs
            if a in values and b in values
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    report = json.dumps(summarize(root), indent=2, allow_nan=False)
    temp = root / "paired.tmp"
    temp.write_text(report + "\n")
    temp.replace(root / "paired.json")
    print(report)
