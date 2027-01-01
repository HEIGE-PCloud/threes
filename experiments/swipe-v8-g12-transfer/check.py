"""Verify the offline V8 teacher experiment and print deal-paired differences."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

STUDENTS = ("base", "recurrent", "action", "latent")
TEACHERS = ("baseline", "scaled", "halving")
SEEDS = (139822, 707311, 412659)
PROBES = (3000, 6000)
GAMES = 8192


def load(folder, key, row):
    def verify(path, digest):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(path)
        return np.load(path, allow_pickle=False)

    g = row["games"]
    ids, length, score, rank = verify(folder / f"{key}.npy", g["sha256"]).T
    np.testing.assert_array_equal(ids, 926500000 + np.arange(GAMES))
    if (length <= 0).any() or (rank > 15).any() or (score < 0).any():
        raise ValueError(f"unfinished game in {key}")
    for field, measured in (
        ("games", GAMES),
        ("mean_score", score.mean()),
        ("median_score", np.median(score)),
        ("wins", (rank == 15).sum()),
        ("early", (length < 200).sum()),
        ("reached", [(rank >= i).sum() for i in range(12, 16)]),
    ):
        np.testing.assert_equal(g[field], measured)
    if key != "original":
        if row["initial_changed"] or row["parameters"] > 1025570:
            raise ValueError("bad initial policy or budget")
        with verify(folder / f"{key}.npz", row["model"]) as arrays:
            np.testing.assert_equal(
                sum(x.size for x in arrays.values()), row["parameters"]
            )
            if not all(np.isfinite(x).all() for x in arrays.values()):
                raise ValueError("invalid EMA")
    return score


def check(folder):
    report = json.loads((folder / "report.json").read_text())
    cfg, results = report["settings"], report["results"]
    if not report["complete"] or not cfg["labels"]["complete"]:
        raise ValueError("unfinished experiment")
    for key, expected in {
        "games": GAMES,
        "simulations": 0,
        "batch": 2048,
        "train": 4194304,
        "held": 131072,
        "seeds": list(SEEDS),
        "probes": list(PROBES),
        "students": list(STUDENTS),
        "teachers": list(TEACHERS),
    }.items():
        np.testing.assert_equal(cfg[key], expected)
    np.testing.assert_equal(len(results), 73)
    print("Original mean", load(folder, "original", results["original"]).mean())
    # Two teacher changes on base and three architecture changes per teacher.
    z = NormalDist().inv_cdf(1 - 0.025 / 11)
    for step in PROBES:
        bank = {}
        print("Updates", step)
        print(
            "student-teacher | score | reference | paired difference | 95% simultaneous interval"
        )
        for student in STUDENTS:
            for method in TEACHERS:
                arm = f"{student}-{method}"
                summary = report["summary"][str(step)][arm]
                keys = [f"{arm}-{seed}-{step}" for seed in SEEDS]
                scores = np.stack([load(folder, k, results[k]) for k in keys])
                np.testing.assert_allclose(scores.mean(1), summary["score_per_seed"])
                np.testing.assert_allclose(scores.mean(), summary["mean_score"])
                bank[arm] = scores
                ref = f"base-{method}" if student != "base" else "base-baseline"
                if arm == ref:
                    print(arm, round(scores.mean()))
                    continue
                diff = scores - bank[ref]
                paired = summary["vs_" + ref]
                np.testing.assert_allclose(diff.mean(1), paired["score_delta_per_seed"])
                delta = diff.mean(0)
                mean, se = delta.mean(), delta.std(ddof=1) / np.sqrt(GAMES)
                np.testing.assert_allclose(
                    paired["paired"]["score"],
                    [mean, mean - 1.96 * se, mean + 1.96 * se],
                )
                print(
                    arm,
                    round(scores.mean()),
                    ref,
                    round(mean),
                    [round(mean - z * se), round(mean + z * se)],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
