"""Audit the age of every search target using only v1 completion metadata."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def timeline(events, seed, lanes, edges):
    """Ticks are zero based. The terminal move is at stop - 1."""
    if len(np.unique(events[:, 0])) != len(events) or np.any(events[:, 1] <= 0):
        raise ValueError("invalid game IDs or lengths")
    # rollout.advance numbers replacements in the same tick/lane order as
    # actor.Trajectories.push, including holdout games and pending completions.
    stop = np.zeros(len(events), dtype=np.int64)
    for i, (deal, length) in enumerate(events[:, :2]):
        parent = deal - seed - lanes
        if parent < -lanes or parent >= i:
            raise ValueError("missing predecessor")
        stop[i] = length + (stop[parent] if parent >= 0 else 0)
    start = stop - events[:, 1]
    if (
        np.any(np.diff(stop) < 0)
        or stop[-1] > edges[-1]
        or not np.array_equal(
            np.searchsorted(edges, start, side="right") - 1, events[:, 4]
        )
        or not np.array_equal(np.searchsorted(edges, stop) - 1, events[:, 5])
    ):
        raise ValueError("completion stream disagrees with model versions")
    return start, stop


def ages(start, stop, edges, ref):
    """Count positions by number of model refreshes since the search."""
    hist = np.zeros(len(edges) - 1, dtype=np.int64)
    for v, (lo, hi) in enumerate(itertools.pairwise(edges)):
        counts = (np.minimum(stop, hi) - np.maximum(start, lo)).clip(0)
        ix = counts > 0
        if np.any(ref[ix] < v):
            raise ValueError("game used before it finished")
        np.add.at(hist, ref[ix] - v, counts[ix])
    if hist.sum() != (stop - start).sum():
        raise ValueError("missing moves")
    hist = np.trim_zeros(hist, "b")
    return {
        "positions": int(hist.sum()),
        "mean": float(np.average(np.arange(len(hist)), weights=hist)),
        "current_fraction": float(hist[0] / hist.sum()),
        "positions_by_age": hist.tolist(),
    }


def audit(root, last):
    cfg = json.loads((root / "settings.json").read_text())
    size = cfg["games"] + cfg["extra"]
    lanes, window = cfg["batch"], cfg["window"]
    if last < window:
        raise ValueError("window includes initial replay")
    parts = []
    edges = [0]
    for gen in range(1, last + 1):
        folder = root / f"gen-{gen:04d}"
        checks = json.loads((folder / "hashes.json").read_text())
        for name in ("episodes.npy", "metrics.json"):
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != checks[name]:
                raise ValueError(f"checksum mismatch for {gen} {name}")
        part = np.load(folder / "episodes.npy", allow_pickle=False)
        metrics = json.loads((folder / "metrics.json").read_text())
        ticks, rem = divmod(metrics["self_play"]["decisions"], lanes)
        if (
            rem
            or part.shape != (size, 7)
            or (part[:, 6] == 0).sum() != cfg["games"]
            or metrics["generation"] != gen
        ):
            raise ValueError("inconsistent generation")
        parts.append(part)
        edges.append(edges[-1] + ticks)
    data = np.concatenate(parts)
    start, stop = timeline(data, cfg["seed"], lanes, edges)
    ref = np.arange(len(data)) // size
    keep = (ref >= last - window) & (data[:, 6] == 0)
    if data[keep, 1].sum() != metrics["replay_rows"]:
        raise ValueError("replay size mismatch")

    def describe(mask):
        if not mask.any():
            return {"games": 0}
        first, end = data[mask, 4:6].T
        return {
            "games": int(mask.sum()),
            "mixed_fraction": float(np.mean(first != end)),
            "median_versions_spanned": float(np.median(end - first + 1)),
            "admission": ages(start[mask], stop[mask], edges, ref[mask]),
        }

    lengths = data[keep, 1].astype(float)
    # Stationary rate approximation. In a game of L moves the sum of all
    # remaining waits is L*(L-1)/2 ticks. One tick costs one move per lane.
    wait_ticks = (lengths * (lengths - 1)).sum() / (2 * lengths.sum())
    estimates = {}
    for width in (2048, 4096, 8192):
        interval = lengths.mean() * size / width
        lag = wait_ticks / interval
        estimates[str(width)] = {
            "admission": float(lag),
            "replay": float(lag + (window - 1) / 2),
        }
    newest = keep & (ref >= last - 5)
    older = keep & ~newest

    def replay_stats(mask):
        return ages(start[mask], stop[mask], edges, np.full(mask.sum(), last - 1))

    return {
        "first_generation": last - window + 1,
        "last_generation": last,
        "lanes": lanes,
        "games_per_fit": cfg["games"],
        "holdout_per_fit": cfg["extra"],
        "window": window,
        "all_games": describe(keep),
        "reached_6144": describe(keep & (data[:, 3] >= 14)),
        "replay": replay_stats(keep),
        "sample_half_from_last_five": {
            "mean": (replay_stats(newest)["mean"] + replay_stats(older)["mean"]) / 2,
            "newest_five_position_fraction": float(
                data[newest, 1].sum() / lengths.sum()
            ),
        }
        if window > 5
        else None,
        "newest_pool_fraction": float(
            data[keep & (ref == last - 1), 1].sum() / lengths.sum()
        ),
        "expected_draws_per_position": cfg["steps"]
        * cfg["train_batch"]
        / float(lengths.sum()),
        "estimated_refreshes_at_fixed_cadence": estimates,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--last", type=int, required=True)
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.last), indent=2, allow_nan=False))
