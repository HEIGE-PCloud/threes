"""Evaluate all four update budgets on a larger independent deal panel."""

import argparse
import csv
import hashlib
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_eval as ev
from . import architecture_trial as trial
from . import attention
from .scale_report import read
from .transformer_budget import BUDGETS, DRAWS, NAME, SEED

START = 582000000
COUNT = 8192


def policies(root):
    selection = read(root / "selection.json")
    step = selection["step"]
    parent = root / "init" / str(step)
    if step == 96000:
        parent = root.parent.parent / "extended" / "results" / "96000" / f"run{SEED}"
    state = parent / f"{NAME}-state-{step}.npz"
    if hashlib.sha256(state.read_bytes()).hexdigest() != selection["sha256"]:
        raise ValueError("wrong parent")
    yield SEED, 0, parent / f"{NAME}-{step}.npz"
    for draw in DRAWS:
        for n in BUDGETS:
            path = root / "refresh" / str(draw) / str(n)
            if read(path / "metrics.json")["step"] != step + n:
                raise ValueError("unexpected model age")
            yield draw, n, path / f"{NAME}-{step + n}.npz"


def run(root, output):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    with output.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["draw", "updates", "id", "moves", "score", "rank"])
        for draw, n, path in policies(root):
            model = attention.mixed(trial.load(path, NAME))
            start = time.perf_counter()
            games = ev.play(model, {"confirm": (START, COUNT)})
            np.testing.assert_array_equal(games[:, 0], np.arange(START, START + COUNT))
            writer.writerows([draw, n, *g] for g in games)
            f.flush()
            print(
                draw,
                n,
                round(time.perf_counter() - start, 2),
                ev.table(games),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    run(args.results, args.csv)
