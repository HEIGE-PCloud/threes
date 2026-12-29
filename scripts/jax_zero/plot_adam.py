"""Plot optimizer trials on common train and validation positions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

STYLES = {
    "reset": ("Reset · original LR", "#b34321", "-"),
    "carry": ("Carry · original LR", "#7044af", "--"),
    "reset_low": ("Reset · low LR", "#037f73", "-"),
    "carry_low": ("Carry · low LR", "#184f9e", "--"),
}


def plot(folder, output):
    meta = json.loads((folder / "experiment.json").read_text())
    a = np.genfromtxt(
        folder / "curves.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    ink, sub = "#152d44", "#516679"
    cycles, steps = len(meta["cycles"]) - 1, meta["steps"]
    first = meta["burn_in"] + 1
    stop = steps * cycles
    x = (a["generation"] - first) * steps + a["updates"]
    fig, axes = plt.subplots(3, 2, figsize=(12.8, 10), dpi=155)
    fig.subplots_adjust(
        left=0.096, right=0.966, bottom=0.128, top=0.801, hspace=0.52, wspace=0.24
    )
    fig.text(
        0.039,
        0.941,
        "Threes   /   What causes the loss spike?",
        size=21,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.04,
        0.899,
        f"Gen {first}–{first + cycles - 1}   ·   {steps:,} updates per cycle   ·   {meta['samples']:,} fixed positions per split   ·   Lower is better",
        size=12,
        color=sub,
    )
    for i, (title, term) in enumerate(
        [
            ("Total loss", "total"),
            ("Policy loss", "policy"),
            ("Discounted value loss", "gain"),
        ]
    ):
        for j, (label, split) in enumerate(
            [("Training", "train"), ("Validation", "valid")]
        ):
            ax = axes[i, j]
            ax.set_title(
                f"{label}   /   {title}",
                loc="left",
                fontsize=12.5,
                color=ink,
                pad=10,
                weight="bold",
            )
            ax.set_axisbelow(True)
            for k in range(1, cycles):
                if k % 2:
                    ax.axvspan(k * steps, (k + 1) * steps, color="#f0f5fa", zorder=-1)
                ax.axvline(k * steps, lw=1.15, color="#8fa2b3")
            ax.grid(axis="y", lw=0.75, color="#dce4e9")
            ax.tick_params(length=0, pad=5, labelsize=9.5, colors=sub)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
            ax.set_xlim(-0.006 * stop, 1.012 * stop)
            ticks = np.linspace(0, stop, cycles * max(1, 6 // cycles) + 1)
            ax.set_xticks(ticks, ["0" if not t else f"{t / 1000:g}k" for t in ticks])
            y = a[split + "_" + term]
            ax.axhline(y[0], color="#8294a5", ls=":", lw=1.3)
            for name, (desc, color, style) in STYLES.items():
                m = a["arm"] == name
                ax.plot(
                    x[m], y[m], label=desc, color=color, ls=style, lw=1.75, alpha=0.95
                )
                ax.scatter(
                    stop,
                    y[m][-1],
                    s=35,
                    edgecolor="white",
                    linewidth=0.65,
                    color=color,
                    zorder=5,
                )
            ax.margins(y=0.1)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.032, 0.884),
        frameon=False,
        labelcolor=ink,
        fontsize=11,
    )
    fig.text(
        0.041,
        0.062,
        f"Updates since Gen {meta['burn_in']}. Vertical lines mark cycle boundaries. The dotted line shows the starting loss.",
        color=sub,
        size=10.7,
    )
    fig.text(
        0.041,
        0.032,
        f"Original LR falls from 100% to 20% each cycle. Low LR stays at 20%. Validation uses separate games from Gen {meta['holdout']}.",
        color=sub,
        size=10.7,
    )
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.output)
