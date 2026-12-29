# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Refit one generation with alternative gain discounts on identical positions."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import compare_selfplay
import mlx.core as mx
import numpy as np
import selfplay
import zero


def sweep(run, out, generation, discounts):
    def folder(i):
        return run / f"gen-{i:04}"

    if generation < 2 or mx.default_device() != mx.gpu:
        raise ValueError("need a previous checkpoint and an MLX GPU")
    settings = json.loads((run / "settings.json").read_text())
    report = json.loads((folder(generation) / "metrics.json").read_text())
    model = zero.load(folder(generation - 1) / "model.npz")
    if (
        model.final_score
        or not model.score
        or model.discount != settings.get("discount", zero.DEFAULT_DISCOUNT)
    ):
        raise ValueError("need a consistent discounted score run")
    baseline = str(model.discount)
    steps = selfplay.update_budget(settings, generation)
    seed = report["self_play"]["seed"]
    val = report["validation"]
    history = range(max(1, generation - settings["window"] + 1), generation + 1)
    replay = [(folder(j) / "self.bin", 1 / len(history)) for j in history]
    positions = 0
    for path, _ in replay:
        rows = zero.read(path, score=True)
        if not np.array_equal(zero.relabel(rows, model.discount)[:, 33], rows[:, 33]):
            raise ValueError(f"could not reproduce original returns for {path}")
        positions += len(rows)
    print(f"Matched {positions} original gain targets", flush=True)
    out.mkdir(parents=True)
    selfplay.write(
        out / "experiment.json",
        {
            "run": str(run.resolve()),
            "generation": generation,
            "steps": steps,
            "seed": seed,
            "discounts": discounts,
            "baseline": model.discount,
            "history": list(history),
            "positions": positions,
            "learning_rate": report["learning_rate"],
        },
    )
    results = {baseline: val}
    for gamma in discounts:
        name = str(gamma)
        if name in results:
            continue
        print(f"Fitting discount {name}", flush=True)
        started = time.monotonic()
        player = zero.fit(
            replace(model, discount=gamma),
            replay,
            steps,
            seed,
            report["learning_rate"],
            relabel_gains=True,
        )
        elapsed = time.monotonic() - started
        checkpoint = out / f"{name}.npz"
        zero.save(player, checkpoint)
        result = zero.play(
            zero.load(checkpoint),
            out / f"{name}.bin",
            val["seed"],
            val["games"],
            val["simulations"],
            settings["batch"],
        )
        result["fit_seconds"] = round(elapsed, 2)
        results[name] = result
        compare_selfplay.summarize(out, baseline, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generation", type=zero.positive, required=True)
    parser.add_argument(
        "--discounts",
        type=zero.discount_factor,
        nargs="+",
        default=[0.95, 0.97, 0.90, 0.98, 0.99, 0.995],
    )
    args = parser.parse_args()
    sweep(args.run, args.output, args.generation, args.discounts)
