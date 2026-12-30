"""Verify the paired replay study and export per-deal results and curves."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .scale_report import read, write
from .transformer_budget import BUDGETS, DRAWS, MILESTONES, NAME, PANELS, SEED, choose
from .transformer_confirm import COUNT, START


def collect(root, output):
    config = read(root / "config.json")
    assert config["seed"] == SEED and config["draws"] == list(DRAWS)
    assert config["train"] == [376, 395] and config["refresh"] == [377, 396]
    init = {n: read(root / "init" / str(n) / "metrics.json") for n in MILESTONES}
    best = choose(init)
    assert read(root / "selection.json")["step"] == best
    curves, games, rows = [], [], []
    tests = {}
    for draw in (SEED, *DRAWS):
        is_init = draw == SEED
        steps = MILESTONES if is_init else BUDGETS
        base = 0 if is_init else best
        folder = root / "init" if is_init else root / "refresh" / str(draw)
        previous = MILESTONES[0] if is_init else best
        seconds = 0.0
        for n in steps:
            path = folder / str(n)
            meta = read(path / "metrics.json")
            assert meta["step"] == n + base and meta["search"]["positions"] == 1595
            label = {"stage": "init" if is_init else "refresh", "draw": draw}
            if previous < n + base:
                log = (path / f"{NAME}.jsonl").read_text().splitlines()
                for line in log:
                    point = json.loads(line)
                    previous += 1000
                    assert point["step"] == previous
                    np.testing.assert_allclose(point["lr"], config["lr"], rtol=1e-6)
                    seconds += point["seconds"]
                    curves.append({**label, "updates": previous - base, **point})
                assert previous == n + base
                np.testing.assert_allclose(point["valid_total"], meta["valid"]["total"])
            label["updates"] = n
            a = np.loadtxt(path / "games.csv", delimiter=",", skiprows=1, dtype=int)
            assert len(a) == sum(count for _, count in PANELS.values())
            for tag, (start, count) in PANELS.items():
                subset = a[(a[:, 0] >= start) & (a[:, 0] < start + count)]
                np.testing.assert_array_equal(
                    subset[:, 0], np.arange(start, start + count)
                )
                assert subset[:, 2].mean() == meta[tag]["mean"]
                assert (subset[:, 3] >= 12).sum() == meta[tag]["reached"][0]
                games.extend(
                    {**label, "panel": tag, "id": i, "moves": m, "score": s, "rank": r}
                    for i, m, s, r in subset
                )
                if tag == "test":
                    tests[draw, n] = subset[:, 2]
            rows.append(
                {
                    **label,
                    "age": previous,
                    "training_seconds": seconds,
                    "train": meta["train"]["total"],
                    "validation": meta["valid"]["total"],
                    "held": meta["held"]["total"],
                    "policy": meta["held"]["policy"],
                    "gain": meta["held"]["gain"],
                    "validation_score": meta["validation"]["mean"],
                    "mean": meta["test"]["mean"],
                    "median": meta["test"]["median"],
                    "moves": meta["test"]["moves"],
                    "reached1536": meta["test"]["reached"][0],
                    "reached3072": meta["test"]["reached"][1],
                    "risky": meta["search"]["moves"],
                }
            )
    differences = compare(tests, best)
    output.mkdir(exist_ok=True, parents=True)
    confirm = root.parent / "confirm.csv"
    if confirm.exists():
        checks = independent(confirm, rows, best)
        differences.extend(compare(checks, 0))
        shutil.copyfile(confirm, output / "confirm.csv")
    for stem, data in (
        ("summary", rows),
        ("curves", curves),
        ("games", games),
        ("paired", differences),
    ):
        write(output / f"{stem}.csv", data)
    return rows, best


def independent(path, rows, best):
    values = np.loadtxt(path, delimiter=",", dtype=int, skiprows=1)
    assert values.shape == ((len(DRAWS) * len(BUDGETS) + 1) * COUNT, 6)
    tests = {}
    for row in rows:
        row.update(confirm_mean="", confirm_1536="", confirm_3072="")
        if row["stage"] == "init" and row["updates"] != best:
            continue
        draw = row["draw"]
        n = 0 if draw == SEED else row["updates"]
        panel = values[(values[:, 0] == draw) & (values[:, 1] == n)]
        np.testing.assert_array_equal(panel[:, 2], np.arange(START, START + COUNT))
        tests[draw, n] = panel[:, 4]
        row.update(
            confirm_mean=panel[:, 4].mean(),
            confirm_1536=int((panel[:, 5] >= 12).sum()),
            confirm_3072=int((panel[:, 5] >= 13).sum()),
        )
    return tests


def compare(tests, baseline):
    # Treat a deal as the sampling unit across all three update streams.
    # These intervals condition on the trained models and exclude training noise.
    differences = []
    policy = {0: tests[SEED, baseline]}
    for n in BUDGETS:
        policy[n] = np.mean([tests[d, n] for d in DRAWS], axis=0)
    for ref in (0, 12000):
        for n in BUDGETS:
            if n == ref:
                continue
            delta = policy[n] - policy[ref]
            width = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
            differences.append(
                {
                    "panel_games": len(delta),
                    "baseline": ref,
                    "updates": n,
                    "delta": delta.mean(),
                    "low": delta.mean() - width,
                    "high": delta.mean() + width,
                }
            )
    return differences


def plot(rows, best, path):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    confirmed = "confirm_mean" in rows[0]
    sizes = (
        "2,048 deals (left) and 8,192 (right)" if confirmed else "2,048 matched deals"
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout=None)
    fig.subplots_adjust(
        left=0.095, right=0.964, bottom=0.14, top=0.79, hspace=0.50, wspace=0.29
    )
    fig.text(
        0.035,
        0.937,
        "How many updates does the Transformer need?",
        size=20,
        weight="bold",
        color="#192D42",
    )
    fig.text(
        0.036,
        0.89,
        f"268k parameters   /   BF16   /   {sizes}   /   Replay refresh starts from {best // 1000}k",
        size=12,
        color="#415872",
    )
    for col, (stage, title, color) in enumerate(
        (
            ("init", "Frozen replay", "#6041A2"),
            ("refresh", "One new generation", "#00776E"),
        )
    ):
        subset = [r for r in rows if r["stage"] == stage]
        initial = next(r for r in rows if r["stage"] == "init" and r["updates"] == best)
        for row, (metric, name) in enumerate(
            (("mean", "Mean score without search"), ("held", "Held-out loss"))
        ):
            if col and confirmed and metric == "mean":
                metric = "confirm_mean"
            ax = axes[row, col]
            ax.set_title(
                f"{title}  ·  {name}",
                loc="left",
                pad=10,
                size=12,
                weight="bold",
                color="#1B344D",
            )
            x = np.array(MILESTONES if col == 0 else (0, *BUDGETS)) // 1000
            y = np.array(
                [
                    [r[metric] for r in subset if r["draw"] == draw]
                    for draw in ((SEED,) if col == 0 else DRAWS)
                ]
            )
            if col:
                y = np.column_stack([np.full(len(y), initial[metric]), y])
                ax.axhline(initial[metric], color="#8498AB", ls="--", lw=1)
                for line in y:
                    ax.plot(x, line, color=color, alpha=0.3, lw=1.3, marker=".", ms=6)
            ax.plot(x, y.mean(0), color=color, lw=2.5, marker="o", ms=6)
            ax.set_xticks(x, [f"{n}k" if n else "0" for n in x])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.yaxis.set_major_formatter(
                StrMethodFormatter("{x:,.0f}" if row == 0 else "{x:.4f}")
            )
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE7EF")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, colors="#415872")
            ax.margins(y=0.12)
    fig.text(
        0.035,
        0.035,
        "Left shows total updates. Right shows additional updates. Thin lines show three sampling runs from the same weights.",
        size=10,
        color="#415872",
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    records, selected = collect(args.results, args.output)
    if args.plot:
        plot(records, selected, args.output / "comparison.png")
