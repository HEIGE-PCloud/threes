"""Measure the saved 12k EMA policies on the same deals as the 24k models."""

import argparse
import csv
import json
from pathlib import Path

import jax
import numpy as np

from . import architecture_eval as ev
from . import architecture_trial as trial


def run(root):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    with (root / "midpoint.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["training_seed", "model", "panel", "seed", "moves", "score", "rank"]
        )
        for folder in sorted(root.glob("run[0-9]*")):
            for model in json.loads((folder / "trial.json").read_text())["params"]:
                w = trial.load(folder / f"{model}-12000.npz", model)
                result = ev.play(w)
                for panel, (start, n) in ev.PANELS.items():
                    games = result[(result[:, 0] >= start) & (result[:, 0] < start + n)]
                    np.testing.assert_array_equal(
                        games[:, 0], np.arange(start, start + n)
                    )
                    writer.writerows([folder.name[3:], model, panel, *x] for x in games)
                    print(
                        folder.name, model, panel, ev.table(games)["mean"], flush=True
                    )
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
