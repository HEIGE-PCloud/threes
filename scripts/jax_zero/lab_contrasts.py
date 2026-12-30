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


def quarter_robustness(root):
    """Do a few lucky deals account for the average score gains?"""
    result = {}
    for folder, full, quarter in [
        ("score-weight", "visits-96000", "quarter-96000"),
        ("line-search", "visits1-0", "quarter1-0"),
        ("line-search", "visits1-32", "quarter1-32"),
    ]:
        path = root / folder
        meta = json.loads((path / "screen.json").read_text())["settings"]
        ids = np.arange(meta["game_seed"], meta["game_seed"] + meta["games"])
        x, y = (
            np.load(path / f"{tag}.npy", allow_pickle=False).astype(np.int64)
            for tag in [full, quarter]
        )
        for panel in (x, y):
            np.testing.assert_array_equal(panel[:, 0], ids)
        delta = y[:, 2] - x[:, 2]
        result[quarter] = {
            "control": full,
            "games": len(x),
            "higher": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
            "score_difference": contrast(delta),
            "moves_difference": contrast(y[:, 1] - x[:, 1]),
            "capped_score_difference": contrast(
                np.minimum(y[:, 2], 3**11) - np.minimum(x[:, 2], 3**11)
            ),
        }
    return {
        "cap": 3**11,
        "interval": "paired mean difference, lower 95%, upper 95%",
        "results": result,
    }


def replay_interaction(root):
    """Difference of the quarter-weight effects on identical deals across windows."""
    report = json.loads((root / "screen.json").read_text())
    cfg = report["settings"]
    if cfg["study"] != "window":
        raise ValueError("expected replay window experiment")
    ids = np.arange(cfg["game_seed"], cfg["game_seed"] + cfg["games"])
    result = {}
    for step in cfg["steps"]:
        arms = {}
        for arm in ["short", "smallq", "wide", "wideq"]:
            tag = f"{arm}-{step}"
            x = np.load(root / f"{tag}.npy", allow_pickle=False)
            np.testing.assert_array_equal(x[:, 0], ids)
            np.testing.assert_allclose(
                x[:, 2].mean(), report["results"][tag]["mean_score"], rtol=0, atol=1e-9
            )
            arms[arm] = x[:, 2].astype(np.float64)
        short = arms["smallq"] - arms["short"]
        wide = arms["wideq"] - arms["wide"]
        result[step] = {
            "quarter_effect_3_generations": contrast(short),
            "quarter_effect_20_generations": contrast(wide),
            "interaction_20_minus_3": contrast(wide - short),
            "quarter_higher_3": int((short > 0).sum()),
            "quarter_higher_20": int((wide > 0).sum()),
        }
    return {
        "games": cfg["games"],
        "training_seed": cfg["seed"],
        "game_seed": cfg["game_seed"],
        "interval": "paired mean difference, lower 95%, upper 95% over deals for these fixed fits",
        "results": result,
    }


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timing", action="store_true")
    mode.add_argument("--window", action="store_true")
    mode.add_argument("--quarter", action="store_true")
    args = parser.parse_args()
    compare = compute
    if args.timing:
        compare = timing
    if args.window:
        compare = replay_interaction
    if args.quarter:
        compare = quarter_robustness
    print(json.dumps(compare(args.folder), indent=2, allow_nan=False))
