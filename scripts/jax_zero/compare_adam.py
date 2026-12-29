"""Estimate paired endpoint differences by resampling whole games."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def effects(data, counts, rng):
    """Ratio of sums over paired games. Each game holds one or more positions."""
    pairs = list(combinations(data, 2))
    deltas = np.column_stack([data[j] - data[i] for i, j in pairs])
    point = deltas.sum(axis=0) / counts.sum()
    replicates = []
    for _ in range(25):
        sample = rng.integers(len(counts), size=(200, len(counts)))
        den = counts[sample].sum(axis=1)
        if not den.all():
            raise ValueError("too few games represented in the probe")
        replicates.append(deltas[sample].sum(axis=1) / den[:, None])
    limits = np.percentile(np.concatenate(replicates), [2.5, 97.5], axis=0)
    for (i, j), value, (low, high) in zip(pairs, point, limits.T):
        yield i, j, value, low, high


def compare(folder):
    info = json.loads((folder / "experiment.json").read_text())
    rng = np.random.default_rng(20261229)
    start = info["burn_in"]
    ids, initial = np.load(folder / f"scores-start-{start}.npy").T
    if (
        len(np.unique(ids)) != len(ids)
        or len(ids) != info["settings"]["validation_games"]
    ):
        raise ValueError("expected unique validation deals")
    scores = {f"start-{start}": initial}
    counts = None
    with (folder / "paired-effects.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "generation",
                "metric",
                "baseline",
                "alternative",
                "difference",
                "ci025",
                "ci975",
            ]
        )
        for cycle in info["cycles"][1:]:
            g = cycle["generation"]
            totals, greedy = {}, {}
            for name in info["arms"]:
                label = f"{name}-{g}"
                deals, points = np.load(folder / f"scores-{label}.npy").T
                if not np.array_equal(deals, ids):
                    raise ValueError("mismatched greedy deals")
                scores[label] = greedy[name] = points
                with np.load(folder / f"loss-{label}.npz") as probe:
                    if counts is None:
                        counts = probe["counts"]
                    if counts.sum() != info["samples"] or not np.array_equal(
                        counts, probe["counts"]
                    ):
                        raise ValueError("mismatched validation groups")
                    totals[name] = probe["sums"][:, 0]
            for metric, data, sizes in (
                ("valid_total", totals, counts),
                ("greedy", greedy, np.ones(len(ids))),
            ):
                for row in effects(data, sizes, rng):
                    writer.writerow([g, metric, *row])
    with (folder / "paired-greedy.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["game_id", *scores])
        writer.writerows(zip(ids, *scores.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
