"""Summarize paired independent fits on a common set of deal IDs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

NAMES = {"cnn-134k": "CNN", "transformer": "Transformer", "hybrid": "Hybrid"}
COLORS = ["#3062ae", "#c54f1a", "#007869"]


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def collect(root):
    summary, curves, games = [], [], []
    speed = read(root / "run381" / "speed.json")
    for run in sorted(root.glob("run[0-9]*")):
        meta = read(run / "trial.json")
        for k, label in NAMES.items():
            rows = [
                json.loads(line)
                for line in (run / (k + ".jsonl")).read_text().splitlines()
            ]
            assert rows[-1]["step"] == meta["updates"] and all(
                x["model"] == k for x in rows
            )
            for row in rows:
                curves.append({"seed": meta["seed"], **row})
            scores = read(run / (k + "-eval.json"))
            search = read(run / (k + "-search.json"))
            assert search["positions"] == 1595
            with (run / (k + "-games.csv")).open() as f:
                obs = list(csv.DictReader(f))
            for panel, base, n in [
                ("validation", 30000000, 512),
                ("fresh", 473000000, 2048),
            ]:
                g = [x for x in obs if x["panel"] == panel]
                assert [int(x["seed"]) for x in g] == list(range(base, base + n))
                assert np.mean([int(x["score"]) for x in g]) == scores[panel]["mean"]
            games.extend({"training_seed": meta["seed"], "model": k, **x} for x in obs)
            summary.append(
                {
                    "seed": meta["seed"],
                    "model": label,
                    "parameters": meta["params"][k],
                    "loss": rows[-1]["valid_total"],
                    "policy": rows[-1]["valid_policy"],
                    "gain": rows[-1]["valid_gain"],
                    "fixed_mean": scores["validation"]["mean"],
                    "fresh_mean": scores["fresh"]["mean"],
                    "fresh_median": scores["fresh"]["median"],
                    "fresh_moves": scores["fresh"]["moves"],
                    "risky_policy": scores["greedy"]["moves"],
                    "risky_256": search["moves"],
                }
            )
    write(root / "summary.csv", summary)
    write(root / "curves.csv", curves)
    write(root / "games.csv", games)
    for k, label in NAMES.items():
        print(
            k,
            "inference (1024/8192)",
            *[int(np.median(speed[str(n)][k])) for n in (1024, 8192)],
        )
        group = [s for s in summary if s["model"] == label]
        print(
            {
                col: round(float(np.mean([g[col] for g in group])), 5)
                for col in list(group[0])[3:]
            }
        )
    return summary, curves, speed


def plot(root, summary, curves, speed):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.7), dpi=145)
    fig.subplots_adjust(
        left=0.084, right=0.96, bottom=0.14, top=0.79, wspace=0.25, hspace=0.48
    )
    ink = "#162f43"
    sub = "#4d6375"
    n = len(summary) // 3
    fig.text(
        0.055,
        0.93,
        "Threes    /    Offline architecture comparison",
        color=ink,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.056,
        0.885,
        f"{n} training seeds   ·   134K parameters   ·   12,000 updates per model   ·   1,024 positions per update",
        color=sub,
        fontsize=11,
    )
    for i, (name, color) in enumerate(zip(NAMES.values(), COLORS, strict=True)):
        fig.text(
            0.056 + i * 0.157,
            0.837,
            "●  " + name,
            color=color,
            weight="bold",
            fontsize=11,
        )
    for a in ax.flat:
        for spine in a.spines.values():
            spine.set_visible(False)
        a.tick_params(colors=sub, length=0, pad=7, labelsize=10)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#e2e9ef")
    for a, key, title in [
        (ax[0, 0], "valid_total", "Held-out loss"),
        (ax[0, 1], "valid_policy", "Held-out policy loss"),
    ]:
        a.set_title(title, loc="left", weight="bold", color=ink, pad=12)
        for k, color in zip(NAMES, COLORS, strict=True):
            y = np.array([x[key] for x in curves if x["model"] == k]).reshape(n, -1)
            x = np.arange(1, y.shape[1] + 1)
            a.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.11)
            a.plot(x, y.mean(0), color=color, lw=2.3, marker="o", ms=3)
        a.set_xticks([1, 3, 6, 9, 12])
        a.set_xlabel("Updates (thousands)", color=sub, labelpad=7)

    def bars(a, title, values):
        a.set_title(title, loc="left", weight="bold", color=ink, pad=12)
        a.bar(list(NAMES.values()), values, color=COLORS, width=0.58)
        for i, v in enumerate(values):
            a.text(
                i,
                v * 1.03,
                f"{v:,.0f}" if v > 100 else f"{v:.2f}M",
                ha="center",
                color=ink,
                weight="bold",
            )
        a.set_ylim(0, max(values) * 1.19)

    bars(
        ax[1, 0],
        "Mean score  /  2,048 fresh deals, no search",
        [
            np.mean([x["fresh_mean"] for x in summary if x["model"] == m])
            for m in NAMES.values()
        ],
    )
    bars(
        ax[1, 1],
        "Inference  /  million positions per second",
        [np.median(speed["8192"][m]) / 1e6 for m in NAMES],
    )
    fig.text(
        0.056,
        0.064,
        "Lines show the seed mean. Shading spans individual seeds. Lower loss is better.",
        size=10,
        color=sub,
    )
    fig.text(
        0.056,
        0.035,
        "Scores use the same deals for every fit. Inference uses batches of 8,192 on the 4090 while the live trainer runs.",
        size=10,
        color=sub,
    )
    fig.savefig(root / "comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    result = collect(args.directory)
    if args.plot:
        plot(args.directory, *result)
