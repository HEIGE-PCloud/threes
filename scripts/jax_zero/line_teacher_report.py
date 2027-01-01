"""Check how often each teacher requests a different move on the noise panel."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from . import line_noise_report as noise


def moves(q, prior=None):
    """Resolve tied PUCT visits by prior. Halving only uses the final scores."""
    if prior is not None:
        q = np.where(q == q.max(1, keepdims=True), np.maximum(prior, 1e-6), -1)
    return 3 - q[:, ::-1].argmax(1)


def summarize(held, teacher_folder, noise_folder):
    settings, _, ids, turns, policies, _, draws = noise.panel(noise_folder, False)
    manifest = noise.read(teacher_folder / "labels.json")
    cfg = manifest["settings"]
    if (
        settings["teacher"] != cfg["checkpoint"]
        or settings["held_sha256"] != cfg["panels"]["held"]
        or cfg["simulations"] != 256
        or settings["repeats"] != 8
    ):
        raise ValueError("mismatched panels")
    with np.load(noise.verify(held, settings["held_sha256"])) as f:
        np.testing.assert_array_equal(ids, f["ids"])
        np.testing.assert_array_equal(turns, f["turns"])
        q = {"baseline": f["rows"][:, 26:30]}
        original = f["move"]
    for name in ("scaled", "halving"):
        path = teacher_folder / f"held-{name}.npy"
        q[name] = np.load(noise.verify(path, manifest["files"][path.name]["sha256"]))
    prior = policies["v8"]
    actions = {
        name: moves(y, None if name == "halving" else prior) for name, y in q.items()
    }
    np.testing.assert_array_equal(actions["baseline"], original)
    raw = moves(prior)
    result = {
        "held_sha256": settings["held_sha256"],
        "positions": len(ids),
        "deals": len(np.unique(ids)),
        "checkpoint": cfg["checkpoint"],
        "teachers": {},
        "disagreements": {},
    }
    for name, choice in actions.items():
        changed = choice != raw
        result["teachers"][name] = {
            "mean_top_probability": float(q[name].max(1).mean()),
            "changes": int(changed.sum()),
            "change_percent": noise.interval(100 * changed, ids),
            "agreement_1024_percent": noise.interval(
                100 * (draws[:, :, 2] == choice).mean(0), ids
            ),
        }
    for a, b in combinations(actions, 2):
        change = actions[a] != actions[b]
        pair = {
            "count": int(change.sum()),
            "percent": noise.interval(100 * change, ids),
        }
        for i, budget in enumerate(noise.BUDGETS):
            pair[str(budget)] = {
                method: noise.interval(
                    100 * (draws[:, :, i] == actions[method]).mean(0) * change,
                    ids,
                    change,
                )
                for method in (a, b)
            }
        result["disagreements"][f"{a}-{b}"] = pair
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            summarize(
                Path("../swipe-distill-g12/results/held.npz"),
                Path("../swipe-teachers-g12/results"),
                Path("../swipe-noise-g12/results"),
            ),
            indent=2,
            allow_nan=False,
        )
    )
