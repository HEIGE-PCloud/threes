"""Decompose policy error and compare paired scores from the V8 search study."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from . import root_report

BUDGETS = (256, 512, 1024)


def read(path):
    return json.loads(path.read_text())


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"checksum failed for {path}")
    return path


def kl(p, q):
    """Natural logs. A zero target makes no contribution."""
    if np.any((p > 0) & (q <= 0)):
        raise ValueError("target outside predicted support")
    return (p * (np.log(np.where(p > 0, p, 1)) - np.log(np.where(q > 0, q, 1)))).sum(-1)


def interval(x, ids, denominator=None):
    """Approximate 95% interval with arbitrary dependence within each deal."""
    if denominator is None:
        denominator = np.ones_like(x)
    mean = x.sum() / denominator.sum()
    _, group = np.unique(ids, return_inverse=True)
    sums = np.bincount(group, weights=x - mean * denominator)
    n = len(sums)
    if n < 2:
        raise ValueError("insufficient deals")
    half = 1.96 * np.sqrt((sums @ sums) * n / (n - 1)) / denominator.sum()
    return [float(mean), float(mean - half), float(mean + half)]


def terms(p, actions, policies):
    """Inputs have shape (repeats, positions, moves) and (repeats, positions)."""
    r = len(p)
    if r < 2 or p.shape[:2] != actions.shape or p.shape[-1] != 4:
        raise ValueError("expected repeated four-way searches")
    avg = p.mean(0)
    # The empirical center uses the target itself. Its KL dispersion is
    # biased low. A center that excludes this target is biased high.
    left = (p.sum(0) - p) / (r - 1)
    noise = kl(p, avg).mean(0)
    upper = kl(p, left).mean(0)
    sq_noise = p.var(0, ddof=1).sum(-1)
    pairs = list(itertools.combinations(range(r), 2))
    values = {
        "different_move_percent": 100
        * np.mean([actions[a] != actions[b] for a, b in pairs], axis=0),
        "pair_tv": np.mean(
            [0.5 * np.abs(p[a] - p[b]).sum(-1) for a, b in pairs], axis=0
        ),
        "kl_empirical": noise,
        "kl_leave_one_out": upper,
        "squared_noise": sq_noise,
    }
    ratios = {}
    for name, q in policies.items():
        total = kl(p, q).mean(0)
        center = kl(avg, q)
        np.testing.assert_allclose(total, noise + center, atol=1e-12)
        sq = ((p - q) ** 2).sum(-1).mean(0)
        values[name + "_kl"] = total
        values[name + "_kl_to_average"] = center
        values[name + "_squared_error"] = sq
        values[name + "_squared_excess"] = sq - sq_noise
        values[name + "_different_move_percent"] = 100 * np.mean(
            actions != (3 - q[:, ::-1].argmax(-1)), axis=0
        )
        ratios[name + "_kl_empirical_share_percent"] = (100 * noise, total)
        ratios[name + "_kl_leave_one_out_share_percent"] = (100 * upper, total)
        ratios[name + "_squared_noise_share_percent"] = (100 * sq_noise, sq)
    return values, ratios


def compare(a, b):
    """Separate nested changes from changes between two different random streams."""
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("unmatched budgets")
    same = (a != b).mean(0)
    n = len(a)
    across = sum(a[i] != b[j] for i in range(n) for j in range(n) if i != j) / (
        n * (n - 1)
    )
    return {"nested_flip_percent": 100 * same, "independent_flip_percent": 100 * across}


def repeat_switch(a, b):
    """When a nested search switches, does a held-out run support the change?"""
    changed = a != b
    n = len(a)
    denom = changed.sum(0) * (n - 1)
    out = {}
    for label, decisions in (("low", a), ("high", b)):
        for choice, pick in (("old", a), ("new", b)):
            hits = sum(
                changed[i] & (decisions[j] == pick[i])
                for i in range(n)
                for j in range(n)
                if i != j
            )
            out[f"{label}_repeats_{choice}_percent"] = (100 * hits, denom)
    return out


def shift(p, q):
    """Estimate the repeatable part of a squared change across nested budgets."""
    delta = q - p
    observed = (delta**2).sum(-1).mean(0)
    # Equivalent to averaging the dot product over *distinct* repeats.
    # This includes the dependence between each tree and its own prefix.
    signal = observed - delta.var(0, ddof=1).sum(-1)
    return signal, observed


def panel(folder, partial):
    manifest = read(folder / "manifest.json")
    cfg = manifest["settings"]
    if cfg["budgets"] != list(BUDGETS) or cfg["exploration"] or cfg["sampling"]:
        raise ValueError("unexpected search configuration")
    r = len(manifest["parts"])
    if r < 2 or (not partial and r != cfg["repeats"]):
        raise ValueError("incomplete repeats")
    with np.load(verify(folder / "panel.npz", manifest["panel"])) as data:
        ids, turns, legal = data["ids"], data["turns"], data["legal"]
        policies = {"v8": data["prior"].astype(float)}
    if len(ids) != cfg["positions"] or len(
        np.unique(np.stack([ids, turns], axis=1), axis=0)
    ) != len(ids):
        raise ValueError("missing or duplicate positions")
    students = read(folder / "students.json")
    with np.load(verify(folder / "students.npz", students["sha256"])) as data:
        np.testing.assert_array_equal(ids, data["ids"])
        np.testing.assert_array_equal(turns, data["turns"])
        for k in students["models"]:
            policies[k] = data[k].astype(float)
    for q in policies.values():
        np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
        if np.any(q[~legal] != 0):
            raise ValueError("invalid masked policy")
        q /= q.sum(1, keepdims=True)
    counts = []
    moves = []
    for i in range(r):
        file = verify(folder / f"repeat-{i}.npz", manifest["parts"][str(i)])
        with np.load(file) as data:
            c, a = data["counts"], data["moves"]
            if (
                (c.sum(-1) != BUDGETS).any()
                or (c[:, 1:] < c[:, :-1]).any()
                or np.any(c * (~legal[:, None, :]))
            ):
                raise ValueError("invalid visit counts")
            np.testing.assert_array_equal(
                np.take_along_axis(c, a[..., None], axis=-1)[..., 0], c.max(-1)
            )
            counts.append(c)
            moves.append(a)
    if len(set(manifest["parts"].values())) != r:
        raise ValueError("identical random streams")
    return cfg, students, ids, turns, policies, np.stack(counts), np.stack(moves)


def summarize(folder, partial=False):
    cfg, students, ids, turns, policies, counts, moves = panel(folder, partial)
    masks = {
        "overall": np.ones(len(ids), bool),
        "opening": turns < 200,
        "middle": (turns >= 200) & (turns < 1200),
        "late": turns >= 1200,
    }
    result = {
        "settings": cfg,
        "models": students["models"],
        "completed": len(moves),
        "stages": {},
    }
    for stage, m in masks.items():
        groups = ids[m]
        result["stages"][stage] = {
            "positions": int(m.sum()),
            "deals": len(np.unique(groups)),
            "budgets": {},
            "changes": {},
        }
    disagreements = []
    for i, n in enumerate(BUDGETS):
        values, ratios = terms(
            counts[:, :, i, :].astype(float) / n, moves[:, :, i], policies
        )
        disagreements.append(values["different_move_percent"])
        for stage, m in masks.items():
            out = {k: interval(x[m], ids[m]) for k, x in values.items()}
            out.update(
                {k: interval(a[m], ids[m], b[m]) for k, (a, b) in ratios.items()}
            )
            result["stages"][stage]["budgets"][str(n)] = out
    for i, j in itertools.combinations(range(len(BUDGETS)), 2):
        values = compare(moves[:, :, i], moves[:, :, j])
        values["change_in_disagreement_pp"] = disagreements[j] - disagreements[i]
        repeats = repeat_switch(moves[:, :, i], moves[:, :, j])
        signal, observed = shift(
            counts[:, :, i] / BUDGETS[i], counts[:, :, j] / BUDGETS[j]
        )
        repeats["repeatable_squared_shift_percent"] = (100 * signal, observed)
        for stage, m in masks.items():
            key = f"{BUDGETS[i]}_to_{BUDGETS[j]}"
            out = {k: interval(x[m], ids[m]) for k, x in values.items()}
            out.update(
                {
                    k: interval(x[m], ids[m], d[m])
                    for k, (x, d) in repeats.items()
                    if d[m].sum()
                }
            )
            result["stages"][stage]["changes"][key] = out
    return result


def games(base, folder, methods=False):
    """Only compare fully completed games on the original control deals."""
    cfg = read(folder / "manifest.json")["settings"]
    verify(base / "games.csv", cfg["control_sha256"])
    values = {}
    pairs = {}
    scores = {}
    reference = None
    for b in BUDGETS:
        source = base if b == 256 else folder / f"v8-g12-s{b}"
        if not (source / "report.json").exists():
            raise ValueError(f"missing {b} games")
        s, ids, metrics = root_report.load(source)
        if (
            s["sha256"],
            s["games"],
            s["seed"],
            s["simulations"],
            s.get("root_method", "baseline"),
        ) != (cfg["teacher"], 2048, 812800000, b, "baseline"):
            raise ValueError("unexpected control or budget")
        if reference is None:
            reference = ids
        np.testing.assert_array_equal(ids, reference)
        values[b] = metrics
        scores[b] = read(source / "report.json")
    for a, b in itertools.combinations(BUDGETS, 2):
        pairs[f"{b}_minus_{a}"] = root_report.paired(values[b], values[a])
    extras = {}
    if methods:
        for name in ("scaled", "halving"):
            source = base.parent / f"v8-g12-s256-{name}"
            s, ids, metrics = root_report.load(source)
            if (s["sha256"], s["simulations"], s["root_method"]) != (
                cfg["teacher"],
                256,
                name,
            ):
                raise ValueError("unexpected search method")
            np.testing.assert_array_equal(ids, reference)
            extras[name] = read(source / "report.json")
            for b in BUDGETS:
                pairs[f"{b}_minus_256_{name}"] = root_report.paired(values[b], metrics)
    return {"games": scores, "paired": pairs, "other_256": extras}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--methods", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    output = (
        games(args.control, args.folder, args.methods)
        if args.control
        else summarize(args.folder, args.partial)
    )
    print(json.dumps(output, indent=2, allow_nan=False))
