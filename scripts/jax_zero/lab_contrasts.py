"""Post-hoc checks on the second training seed's paired, zero-search games."""

import argparse
import json
from pathlib import Path

import numpy as np


def contrast(delta):
    avg = float(np.mean(delta))
    radius = 1.96 * float(np.std(delta, ddof=1)) / np.sqrt(len(delta))
    return [avg, float(avg - radius), float(avg + radius)]


def timing(root):
    """Match already saved checkpoints that finish just below the time target."""
    report = json.loads((root / "screen.json").read_text())
    settings = report["settings"]
    steps = settings["steps"]
    midpoint = steps[len(steps) // 2]
    baseline = f"standard-{midpoint}"
    seconds = report["results"][baseline]["train_seconds"]
    pairs = {}
    for arm in settings["models"][1:]:
        tag = f"{arm}-{max(steps)}"
        row = report["results"].get(tag)
        if row and 0.95 * seconds <= row["train_seconds"] < seconds:
            a, b = (
                np.load(root / f"{key}.npy", allow_pickle=False)
                for key in (tag, baseline)
            )
            np.testing.assert_array_equal(a[:, 0], b[:, 0])
            pairs[tag] = {
                "time_control_step": midpoint,
                "time_control_seconds": seconds,
                "vs_time": contrast(a[:, 2] - b[:, 2]),
            }
    return pairs


def compute(root):
    def load(name):
        return np.load(root / f"{name}.npy", allow_pickle=False)

    v, c, v2, c2 = (
        load(n)
        for n in ("visits-12000", "correct-12000", "visits-48000", "correct-48000")
    )
    settings = json.loads((root / "screen.json").read_text())["settings"]
    seed = settings["game_seed"]
    for rows in (v, c, v2, c2):
        np.testing.assert_array_equal(
            rows[:, 0], np.arange(seed, seed + settings["games"])
        )
    cap = 3**11
    # Cap both scores in every pair, keeping all games in the panel.
    return {
        "games": len(v),
        "game_seed": seed,
        "paired_difference_interval": "mean, lower 95%, upper 95%",
        "correct_12k_minus_visits_48k": contrast(c[:, 2] - v2[:, 2]),
        "correct_48k_minus_correct_12k": contrast(c2[:, 2] - c[:, 2]),
        "visits_48k_minus_visits_12k": contrast(v2[:, 2] - v[:, 2]),
        "change_in_advantage_from_12k_to_48k": contrast(
            (c2[:, 2] - v2[:, 2]) - (c[:, 2] - v[:, 2])
        ),
        "cap": cap,
        "capped_correct_48k_minus_visits_48k": contrast(
            np.minimum(c2[:, 2], cap) - np.minimum(v2[:, 2], cap)
        ),
        "correct_48k_wins_id_moves_points_rank": c2[c2[:, 3] == 15].tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            (timing if args.timing else compute)(args.folder), indent=2, allow_nan=False
        )
    )
