"""Plot the six aligned fixed-sample curves from an offline budget experiment."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


def plot(folder, output):
    meta = json.loads((folder / "experiment.json").read_text())
    a = np.genfromtxt(folder / "curves.csv", delimiter=",", names=True)
    colors = ["#315da9", "#d05a16", "#008375", "#953580", "#65702d"]
    ink, sub = "#153148", "#506677"
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.8), dpi=160)
    fig.subplots_adjust(
        left=0.102, right=0.966, bottom=0.12, top=0.806, hspace=0.57, wspace=0.24
    )
    fig.text(
        0.04,
        0.939,
        "Threes   /   Training and validation loss",
        weight="bold",
        color=ink,
        size=21,
    )
    fig.text(
        0.041,
        0.895,
        f"Gen {meta['start']} checkpoint   ·   {meta['positions']:,} replay positions   ·   Batch {meta['batch']:,}   ·   Lower is better",
        size=11.6,
        color=sub,
    )
    end = max(meta["budgets"]) / 1000
    for i, (name, key) in enumerate(
        [
            ("Total loss", "total"),
            ("Policy loss", "policy"),
            ("Discounted value loss", "gain"),
        ]
    ):
        for j, (group, split) in enumerate(
            [("Training", "train"), ("Validation", "valid")]
        ):
            ax = axes[i, j]
            ax.set_title(
                f"{group}   /   {name}",
                loc="left",
                fontsize=12.7,
                color=ink,
                pad=10,
                weight="bold",
            )
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=0.8, color="#dbe5eb")
            ax.tick_params(length=0, pad=6, labelsize=9.8, colors=sub)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.set_xlim(-0.012 * end, 1.015 * end)
            ax.set_xticks(
                np.linspace(0, end, 5),
                [f"{t:g}k" if t else "0" for t in np.linspace(0, end, 5)],
            )
            y = a[split + "_" + key]
            ax.axhline(y[0], color="#8294a5", ls="--", lw=1.1)
            for k, budget in enumerate(meta["budgets"]):
                m = a["budget"] == budget
                x = a["updates"][m] / 1000
                col = colors[k % len(colors)]
                ax.plot(
                    x, y[m], label=f"{budget:,} updates", color=col, lw=1.8, alpha=0.94
                )
                ax.scatter(
                    x[-1], y[m][-1], s=55, color=col, edgecolor="white", zorder=5
                )
            ax.margins(y=0.12)
    axes[0, 0].plot([], [], ls="--", lw=1.1, color="#8294a5", label="Starting loss")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=len(meta["budgets"]) + 1,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.887),
        frameon=False,
        labelcolor=ink,
        fontsize=10,
    )
    fig.text(
        0.041,
        0.052,
        f"Each point uses the same {meta['samples']:,} positions per split. Training uses G{meta['train'][0]}–{meta['train'][1]}. Validation uses separate G{meta['holdout']} games.",
        color=sub,
        size=10.5,
    )
    fig.text(
        0.041,
        0.026,
        f"Raw losses measured every {meta['interval']:,} updates. Dots mark the endpoints. Each run decays its learning rate over its full budget.",
        color=sub,
        size=10.5,
    )
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.output)
