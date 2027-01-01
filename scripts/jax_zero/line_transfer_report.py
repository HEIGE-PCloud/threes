"""Conditional, deal-paired comparisons across matched training seeds."""

from pathlib import Path

import numpy as np

from . import root_report


def tag(student, method, seed, step):
    return f"{student}-{method}-{seed}-{step}"


def metrics(games):
    _, moves, scores, ranks = games.T
    return np.stack(
        (scores, 100 * (moves < 200), 100 * (ranks >= 14), 100 * (ranks == 15)), axis=1
    )


def compare(a, b):
    """Average effects per deal before estimating uncertainty across deals."""
    if a.ndim != 3 or a.shape != b.shape or a.shape[-1] != 4:
        raise ValueError("mismatched seed by deal results")
    return {
        "score_delta_per_seed": (a[:, :, 0] - b[:, :, 0]).mean(1).tolist(),
        "paired": root_report.paired(a.mean(0), b.mean(0)),
    }


def summarize(folder, report):
    cfg = report["settings"]
    seeds, methods, students = cfg["seeds"], cfg["teachers"], cfg["students"]
    ids = np.arange(cfg["games"]) + cfg["deal"]
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate training seed")

    def read(key):
        games = np.load(Path(folder) / f"{key}.npy", allow_pickle=False)
        np.testing.assert_array_equal(games[:, 0], ids)
        if np.any(games[:, 1] <= 0) or np.any(games[:, 2] < 0):
            raise ValueError("missing games")
        return metrics(games)

    original = np.broadcast_to(read("original"), (len(seeds), len(ids), 4))
    summary = {}
    for step in cfg["probes"]:
        bank = {}
        comparisons = {}
        for student in students:
            for method in methods:
                keys = [tag(student, method, seed, step) for seed in seeds]
                if any(key not in report["results"] for key in keys):
                    continue
                label = f"{student}-{method}"
                scores = bank[label] = np.stack([read(key) for key in keys])
                comparisons[label] = {
                    "mean_score": float(scores[:, :, 0].mean()),
                    "score_per_seed": scores[:, :, 0].mean(1).tolist(),
                    "early_percent": float(scores[:, :, 1].mean()),
                    "6144_percent": float(scores[:, :, 2].mean()),
                    "win_percent": float(scores[:, :, 3].mean()),
                    "vs_original": compare(scores, original),
                }
        for student in students:
            for method in methods:
                label = f"{student}-{method}"
                if label not in bank:
                    continue
                for ref in {
                    f"base-{method}",
                    f"{student}-baseline",
                    f"{student}-scaled",
                    "base-baseline",
                }:
                    if ref != label and ref in bank:
                        comparisons[label]["vs_" + ref] = compare(
                            bank[label], bank[ref]
                        )
        summary[str(step)] = comparisons
    return summary
