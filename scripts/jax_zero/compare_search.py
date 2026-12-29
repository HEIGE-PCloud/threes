"""Compare fixed-budget search trials with paired confidence intervals."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def load(folder):
    settings = json.loads((folder / "settings.json").read_text())
    ids = np.arange(settings["games"]) + settings["seed"]
    results = {}
    for sims in settings["simulations"]:
        rows = np.genfromtxt(
            folder / f"games-{sims}.csv",
            names=True,
            delimiter=",",
            dtype=np.int64,
            ndmin=1,
        )
        if (
            len(rows) != len(ids) * len(settings["generations"])
            or not (rows["simulations"] == sims).all()
        ):
            raise ValueError("wrong budget or game count")
        for g in settings["generations"]:
            games = np.sort(rows[rows["generation"] == g], order="seed")
            if not np.array_equal(ids, games["seed"]):
                raise ValueError("missing, duplicate or unexpected deal")
            results[g, sims] = games
    return settings, results


def metrics(rows):
    return {
        "score": rows["score"],
        "moves": rows["moves"],
        **{
            f"reach_{3 * 2 ** (rank - 3)}": 100.0 * (rows["rank"] >= rank)
            for rank in range(12, 16)
        },
    }


def pairs(settings):
    generations = sorted(settings["generations"])
    budgets = sorted(settings["simulations"])
    for s in budgets:
        for g, h in combinations(generations, 2):
            yield (g, s), (h, s)
    for g in generations:
        for s, t in combinations(budgets, 2):
            yield (g, s), (g, t)


def summarize(folder):
    cfg, results = load(folder)
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "generation",
                "simulations",
                "games",
                "mean_score",
                "median_score",
                "mean_moves",
                "pct1536",
                "pct3072",
                "pct6144",
                "pct12288",
            ]
        )
        for (g, s), rows in results.items():
            means = [x.mean() for x in metrics(rows).values()]
            writer.writerow(
                [g, s, len(rows), means[0], np.median(rows["score"]), *means[1:]]
            )

    # The same resampled deal IDs apply to all models and budgets. Resample
    # paired differences to preserve the covariance between two results.
    rng = np.random.default_rng(20261229)
    n = cfg["games"]
    counts = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    with (folder / "differences.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "from_generation",
                "from_sims",
                "to_generation",
                "to_sims",
                "metric",
                "difference",
                "ci025",
                "ci975",
            ]
        )
        for a, b in pairs(cfg):
            before, after = metrics(results[a]), metrics(results[b])
            delta = np.stack([after[key] - before[key] for key in before], axis=1)
            limits = np.percentile(counts @ delta / n, [2.5, 97.5], axis=0)
            for key, mean, (lo, hi) in zip(before, delta.mean(0), limits.T):
                writer.writerow([*a, *b, key, mean, lo, hi])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
