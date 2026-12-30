"""Validate and summarize scale_trial outputs without loading any checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

NAMES = {
    "cnn-134k": "CNN 134K",
    "cnn-268k": "CNN 268K",
    "hybrid-268k": "Hybrid 268K",
    "transformer-268k": "Transformer 268K",
}
COLORS = ["#44658e", "#007966", "#ba4c13", "#8750ae"]


def read(p):
    return json.loads(p.read_text())


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect(root, additional=None):
    fits, curves, games = [], [], []
    sources = [root] if additional is None else [root, additional]
    speed, mid = {}, {}
    runs = sorted(p.name for p in root.glob("run[0-9]*"))
    for source in sources:
        assert sorted(p.name for p in source.glob("run[0-9]*")) == runs
        rates = read(source / runs[0] / "speed.json")["8192"]
        assert not speed.keys() & rates.keys()
        speed.update(rates)
        with (source / "midpoint.csv").open() as f:
            for row in csv.DictReader(f):
                if row["panel"] == "fresh":
                    key = (int(row["training_seed"]), row["model"])
                    mid.setdefault(key, []).append(
                        (int(row["seed"]), int(row["score"]))
                    )
    assert speed.keys() == NAMES.keys()
    for run_id in runs:
        locations = {}
        settings = None
        for source in sources:
            run = source / run_id
            info = read(run / "trial.json")
            params = info.pop("params")
            if settings is None:
                settings = info
            assert settings == info
            for name, n in params.items():
                assert name not in locations
                locations[name] = (run, n)
        seed = settings["seed"]
        for name in NAMES:
            run, parameters = locations[name]
            deals = mid[seed, name]
            assert [d[0] for d in deals] == list(range(473000000, 473002048))
            history = [
                json.loads(x) for x in (run / f"{name}.jsonl").read_text().splitlines()
            ]
            assert [x["step"] for x in history] == list(
                range(1000, settings["updates"] + 1, 1000)
            )
            curves.extend({"seed": seed, **x} for x in history)
            last = history[-1]
            ev = read(run / f"{name}-eval.json")
            risk = read(run / f"{name}-search.json")
            assert risk["positions"] == 1595
            with (run / f"{name}-games.csv").open() as f:
                panel = list(csv.DictReader(f))
            for label, start, n in [
                ("fresh", 473000000, 2048),
                ("validation", 30000000, 512),
            ]:
                r = [x for x in panel if x["panel"] == label]
                assert [int(x["seed"]) for x in r] == list(range(start, start + n))
                assert np.mean([int(x["score"]) for x in r]) == ev[label]["mean"]
            games.extend({"training_seed": seed, "model": name, **x} for x in panel)
            fits.append(
                {
                    "seed": seed,
                    "model": name,
                    "parameters": parameters,
                    "fresh_12k": np.mean([d[1] for d in deals]),
                    "loss": last["valid_total"],
                    "raw_loss": last["raw_valid_total"],
                    "policy_loss": last["valid_policy"],
                    "gain_loss": last["valid_gain"],
                    "train_loss": last["train_loss"],
                    "validation": ev["validation"]["mean"],
                    "fresh": ev["fresh"]["mean"],
                    "fresh_median": ev["fresh"]["median"],
                    "fresh_moves": ev["fresh"]["moves"],
                    "risky_policy": ev["greedy"]["moves"],
                    "risky_256": risk["moves"],
                    "steady_seconds_per_1k": np.median(
                        [x["seconds"] for x in history[1:]]
                    ),
                    "inferences_per_s": np.median(speed[name]),
                }
            )
    write(root / "summary.csv", fits)
    write(root / "curves.csv", curves)
    write(root / "games.csv", games)
    for name in NAMES:
        print(
            name,
            {
                k: round(float(np.mean([r[k] for r in fits if r["model"] == name])), 5)
                for k in fits[0]
                if k not in ("model", "seed")
            },
        )
    return fits, curves


def plot(fits, curves, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    seeds = sorted({x["seed"] for x in fits})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.1))
    fig.subplots_adjust(
        left=0.084, right=0.97, top=0.79, bottom=0.12, hspace=0.47, wspace=0.235
    )
    fig.text(
        0.033,
        0.935,
        "Threes   /   Offline architecture comparison",
        fontsize=21,
        weight="bold",
        color="#15293a",
    )
    fig.text(
        0.034,
        0.887,
        "Gen 376–395 training   ·   Gen 396–399 holdout   ·   24,000 updates   ·   Adam with warmup and EMA",
        fontsize=12,
        color="#485c69",
    )
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e2e7ec")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor="#435468", pad=6, labelsize=9)
    for ax, key, title in zip(
        axes[0],
        ["valid_total", "valid_policy"],
        ["Held-out total loss", "Held-out policy loss"],
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", pad=9)
        for (name, label), color in zip(NAMES.items(), COLORS, strict=True):
            y = np.array(
                [
                    [
                        x[key]
                        for x in curves
                        if x["seed"] == seed
                        and x["model"] == name
                        and x["step"] >= 6000
                    ]
                    for seed in seeds
                ]
            )
            t = np.arange(6, 25)
            ax.fill_between(t, y.min(0), y.max(0), color=color, alpha=0.14)
            ax.plot(t, y.mean(0), color=color, label=label, lw=2.5)
        ax.set_xticks(
            [6, 9, 12, 15, 18, 21, 24], ["6k", "9k", "12k", "15k", "18k", "21k", "24k"]
        )
        ax.set_xlim(6, 24)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
    for ax, key, title in zip(
        axes[1],
        ["fresh", "risky_256"],
        [
            "Mean score on 2,048 deals without search",
            "Risky moves with 256 simulations  ·  lower is better",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", pad=9)
        for j, (name, color) in enumerate(zip(NAMES, COLORS, strict=True)):
            y = np.array([x[key] for x in fits if x["model"] == name])
            ax.bar(j, y.mean(), width=0.6, color=color, alpha=0.89)
            ax.scatter(
                j + np.linspace(-0.11, 0.11, len(y)),
                y,
                color="#162c39",
                edgecolor="white",
                s=34,
                zorder=4,
            )
            ax.annotate(
                f"{y.mean():,.1f}",
                (j, y.max()),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
            )
        ax.set_xticks(range(len(NAMES)), NAMES.values())
        ax.set_ylim(0, ax.get_ylim()[1] * 1.19)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.text(
        0.035,
        0.026,
        "Shading and dots show variation across training seeds. Risk counts use 1,595 selected positions from Gen 128 early losses.",
        fontsize=10,
        color="#485c69",
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--additional", type=Path)
    args = parser.parse_args()
    results = collect(args.root, args.additional)
    if args.plot:
        plot(*results, args.plot)
