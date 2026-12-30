"""Aggregate the two resumed models and verify all paired evaluation panels."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .scale_report import read, write

MODELS = ("hybrid-268k", "transformer-268k")
SEEDS = (401, 402, 403)
COLORS = ("#BF5119", "#67439D")


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def collect(root, mixed):
    import json

    fits, curves, games, perf = [], [], [], []
    ext = root / "extended"
    stages = [(24000, "fp32"), (48000, "fp32"), (96000, "fp32")]
    if mixed:
        stages.append((48000, "bf16"))
    for name in MODELS:
        for seed in SEEDS:
            run = f"run{seed}"
            parent = (root if name == MODELS[0] else root / "pure") / "runs" / run
            if not parent.is_dir():
                parent = root / "runs" / run
            for end, precision in stages:
                if precision == "bf16" and name != MODELS[1]:
                    continue
                if end == 24000:
                    folder = parent
                elif precision == "bf16":
                    folder = ext / "mixed" / "transformer" / run
                else:
                    folder = ext / "results" / str(end) / run
                meta = read(folder / "trial.json")
                start = meta.get("start_step", 0)
                if start:
                    source = (
                        parent if start == 24000 else ext / "results" / str(start) / run
                    )
                    w = source / f"{name}-state-{start}.npz"
                    assert (
                        hashlib.sha256(w.read_bytes()).hexdigest()
                        == meta["parent_sha256"][name]
                    )
                assert (
                    meta["seed"] == seed
                    and meta["updates"] == end
                    and meta["params"][name] == 268126
                )
                assert meta["train"] == [376, 395] and meta["valid"] == [396, 399]
                history = [
                    json.loads(l)
                    for l in (folder / f"{name}.jsonl").read_text().splitlines()
                ]
                assert [r["step"] for r in history] == list(
                    range(start + 1000, end + 1, 1000)
                )
                curves.extend(
                    {"precision": precision, "seed": seed, **r} for r in history
                )
                last = history[-1]
                ev = read(folder / f"{name}-eval.json")
                risk = read(folder / f"{name}-search.json")
                assert risk["positions"] == 1595
                gs = records(folder / f"{name}-games.csv")
                for panel, first, count in [
                    ("validation", 30000000, 512),
                    ("fresh", 473000000, 2048),
                ]:
                    rows = [x for x in gs if x["panel"] == panel]
                    assert [int(x["seed"]) for x in rows] == list(
                        range(first, first + count)
                    )
                    assert np.mean([int(x["score"]) for x in rows]) == ev[panel]["mean"]
                games.extend(
                    {
                        "training_seed": seed,
                        "model": name,
                        "updates": end,
                        "precision": precision,
                        **x,
                    }
                    for x in gs
                )
                fits.append(
                    {
                        "seed": seed,
                        "model": name,
                        "updates": end,
                        "precision": precision,
                        "loss": last["valid_total"],
                        "train": last["train_total"],
                        "raw_valid": last["raw_valid_total"],
                        "policy": last["valid_policy"],
                        "gain": last["valid_gain"],
                        "validation": ev["validation"]["mean"],
                        "fresh": ev["fresh"]["mean"],
                        "moves": ev["fresh"]["moves"],
                        "reached1536": ev["fresh"]["reached"][0],
                        "risky_policy": ev["greedy"]["moves"],
                        "risky_256": risk["moves"],
                        "seconds_per_1k": float(
                            np.median([x["seconds"] for x in history[1:]])
                        ),
                    }
                )
            if mixed and name == MODELS[1]:
                raw = read(folder / f"{name}-precision.json")
                for k in ("fp32", "bf16"):
                    perf.append(
                        {
                            "seed": seed,
                            "model": name,
                            "precision": k,
                            "policy_agreement": raw["policy_agreement"],
                            "search_agreement": raw["search_agreement"],
                            "policy_tv": raw["mean_policy_tv"],
                            "value_mae": raw["mean_abs_value_error"],
                            "risky_256": raw["risky"][k],
                            "fresh": raw["policy_play"][k]["mean"],
                            "inference_1024": np.median(raw["inference"]["1024"][k])
                            if seed == 401
                            else "",
                            "inference_8192": np.median(raw["inference"]["8192"][k])
                            if seed == 401
                            else "",
                            "search_8192": np.median(
                                raw["search_decisions_per_second"][k]
                            )
                            if seed == 401
                            else "",
                        }
                    )
    for filename, rows in (
        ("summary", fits),
        ("curves", curves),
        ("games", games),
        ("inference", perf),
    ):
        if rows:
            write(ext / f"{filename}.csv", rows)
    for name in MODELS:
        for end, precision in stages:
            if precision == "bf16" and name != MODELS[1]:
                continue
            sub = [
                x
                for x in fits
                if x["model"] == name
                and x["updates"] == end
                and x["precision"] == precision
            ]
            print(
                name,
                end,
                precision,
                {
                    k: round(float(np.mean([x[k] for x in sub])), 5)
                    for k in list(sub[0])[4:]
                },
            )
    return fits, curves


def plot(fits, curves, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8))
    fig.subplots_adjust(
        left=0.078, right=0.969, top=0.793, bottom=0.13, hspace=0.52, wspace=0.20
    )
    fig.text(
        0.035,
        0.923,
        "Threes   /   Extending the attention models",
        fontsize=21,
        weight="bold",
        color="#162638",
    )
    fig.text(
        0.035,
        0.878,
        "268,126 parameters each   ·   Frozen replay   ·   Three training seeds   ·   FP32 training and inference",
        fontsize=12,
        color="#405369",
    )
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e3eaf0")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelcolor="#435468")
    for ax, key, title in zip(
        axes.flat,
        ["fresh", "risky_256", "valid_policy", "valid_gain"],
        [
            "Mean score without search",
            "Risky moves with 256 simulations",
            "Held-out policy loss",
            "Held-out discounted gain loss",
        ],
        strict=True,
    ):
        ax.set_title(title, weight="bold", fontsize=13, loc="left", pad=12)
        for j, (name, color) in enumerate(zip(MODELS, COLORS, strict=True)):
            label = name.split("-")[0].capitalize()
            if key in ("fresh", "risky_256"):
                x = np.arange(3) + (j - 0.5) * 0.33
                y = np.array(
                    [
                        [
                            r[key]
                            for r in fits
                            if r["seed"] == s
                            and r["precision"] == "fp32"
                            and r["model"] == name
                        ]
                        for s in SEEDS
                    ]
                )
                ax.bar(x, y.mean(0), width=0.31, color=color, alpha=0.91, label=label)
                for i, offset in enumerate([-0.065, 0, 0.065]):
                    ax.scatter(
                        x + offset,
                        y[i],
                        s=22,
                        zorder=4,
                        c="#1d3040",
                        edgecolor="white",
                        linewidth=0.9,
                    )
                for t, value, high in zip(x, y.mean(0), y.max(0), strict=True):
                    text = f"{value:,.0f}" if key == "fresh" else f"{value:.1f}"
                    ax.annotate(
                        text,
                        (t, high),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha="center",
                        weight="bold",
                        color=color,
                        fontsize=10,
                    )
                ax.set_xticks(range(3), ["24k", "48k", "96k"])
            else:
                x = np.arange(24, 97)
                y = np.array(
                    [
                        [
                            r[key]
                            for r in curves
                            if r["seed"] == s
                            and r["precision"] == "fp32"
                            and r["step"] >= 24000
                            and r["model"] == name
                        ]
                        for s in SEEDS
                    ]
                )
                ax.plot(x, y.mean(0), color=color, lw=2.6, label=label)
                ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.14)
                ax.set_xlim(24, 96)
                ax.set_xticks(
                    [24, 36, 48, 60, 72, 84, 96],
                    [f"{t}k" for t in [24, 36, 48, 60, 72, 84, 96]],
                )
        if key in ("fresh", "risky_256"):
            ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[1, 0].legend(frameon=False, fontsize=10, loc="upper right")
    fig.text(
        0.036,
        0.025,
        "Scores use 2,048 paired deals. Risk counts use 1,595 selected positions. Dots and shaded ranges show seed variation.",
        color="#435468",
        fontsize=10,
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--plot", type=Path)
    a = parser.parse_args()
    result = collect(a.root, a.mixed)
    if a.plot:
        plot(*result, a.plot)
