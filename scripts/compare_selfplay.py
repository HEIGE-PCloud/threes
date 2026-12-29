# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Replay one completed discounted generation with different search rewards and fit budgets."""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import selfplay
import zero


def scores_by_deal(path, games):
    # Replays arrive in completion order. The opening board, hint and counter
    # uniquely identify a deal in this run. Reject ambiguous pairings.
    rows = zero.read(path, score=True)
    scores = {}
    offset = 0
    while offset < len(rows):
        row = rows[offset]
        length = int(row[31])
        if (
            length < 1
            or offset + length > len(rows)
            or rows[offset + length - 1, 31] != 1
        ):
            raise ValueError(f"invalid episode in {path}")
        key = row[:22].tobytes()
        if key in scores:
            raise ValueError(f"duplicate opening in {path}")
        scores[key] = float(row[32])
        offset += length
    if len(scores) != games:
        raise ValueError(f"expected {games} deals in {path}")
    return scores


def paired(reference, candidate):
    if candidate.keys() != reference.keys():
        raise ValueError("different validation deals")
    differences = np.array([candidate[k] - reference[k] for k in sorted(reference)])
    # Resample whole deals, keeping the two scores paired.
    rng = np.random.default_rng(0)
    means = np.concatenate(
        [
            rng.choice(differences, (100, len(differences))).mean(axis=1)
            for _ in range(100)
        ]
    )
    return {
        "higher": int((differences > 0).sum()),
        "lower": int((differences < 0).sum()),
        "ties": int((differences == 0).sum()),
        "mean_delta": float(differences.mean()),
        "mean_delta_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def summarize(out, baseline, results):
    games = results[baseline]["games"]
    reference = scores_by_deal(results[baseline]["path"], games)
    for name, metrics in results.items():
        if name != baseline:
            scores = scores_by_deal(metrics["path"], games)
            metrics["vs_baseline"] = paired(reference, scores)
    selfplay.write(out / "results.json", results)


def compare_policies(run, out, generation, baseline, results, seed):
    """Evaluate each distinct checkpoint without using its value estimate."""
    folder = out / "policy"
    folder.mkdir()
    metrics = {}
    for name in results:
        if name == "switch-only":
            continue  # Same model as baseline, different value head during search only.
        path = (
            run / f"gen-{generation:04}" / "model.npz"
            if name == baseline
            else out / f"{name}.npz"
        )
        metrics[name] = zero.play(
            zero.load(path), folder / f"{name}.bin", seed, 4096, 0, 2048
        )
    summarize(folder, baseline, metrics)


def compare(run, out, generation, budgets, policy_seed=None):
    if generation < 2 or mx.default_device() != mx.gpu:
        raise ValueError("need a previous checkpoint and an MLX GPU")

    def folder(i):
        return run / f"gen-{i:04}"

    settings = json.loads((run / "settings.json").read_text())
    report = json.loads((folder(generation) / "metrics.json").read_text())
    spec = report["self_play"]
    val = report["validation"]
    model = zero.load(folder(generation - 1) / "model.npz")
    if not model.score or model.final_score or spec.get("reward") != "discounted":
        raise ValueError("need a completed discounted self-play run")
    baseline_steps = selfplay.update_budget(settings, generation)
    if baseline_steps not in budgets:
        raise ValueError("include the original step budget for comparison")
    if policy_seed is not None:
        if not 0 <= policy_seed <= 2**64 - 4096:
            raise ValueError("policy seeds must fit in u64")
        for start, size in (
            (settings["seed"], settings["games"] * generation),
            (val["seed"], val["games"]),
        ):
            if policy_seed < start + size and start < policy_seed + 4096:
                raise ValueError("policy seeds overlap training or validation")
    out.mkdir(parents=True)
    selfplay.write(
        out / "experiment.json",
        {
            "run": str(run.resolve()),
            "generation": generation,
            "steps": budgets,
            "policy_seed": policy_seed,
            "baseline": report,
            "settings": settings,
        },
    )

    def play(player, name, options, explore):
        result = zero.play(
            player,
            out / f"{name}.bin",
            options["seed"],
            options["games"],
            options["simulations"],
            settings["batch"],
            explore=explore,
            pipeline=explore and spec.get("pipeline", False),
        )
        selfplay.write(out / f"{name}.json", result)
        return result

    model.final_score = True
    play(model, "final-self", spec, True)
    history = range(max(1, generation - settings["window"] + 1), generation + 1)
    results = {}
    for final in (False, True):
        mode = "final" if final else "discounted"
        model.final_score = final
        replay = [(folder(i) / "self.bin", 1 / len(history)) for i in history]
        if final:
            replay[-1] = (out / "final-self.bin", 1 / len(history))
        for steps in budgets:
            name = f"{mode}-{steps}"
            if not final and steps == baseline_steps:
                candidate = zero.load(folder(generation) / "model.npz")
                results[name] = val
                # Separate the immediate effect of changing search from learning new targets.
                candidate.final_score = True
                results["switch-only"] = play(candidate, "switch-only", val, False)
            else:
                results[name] = fit_and_validate(
                    model,
                    replay,
                    steps,
                    spec["seed"],
                    report["learning_rate"],
                    out,
                    name,
                    val,
                    settings["batch"],
                )
    baseline = f"discounted-{baseline_steps}"
    summarize(out, baseline, results)
    if policy_seed is not None:
        compare_policies(run, out, generation, baseline, results, policy_seed)


def fit_and_validate(model, replay, steps, seed, lr, out, name, val, batch):
    print(f"Fitting {name}", flush=True)
    start = time.monotonic()
    candidate = zero.fit(model, replay, steps, seed, lr)
    seconds = time.monotonic() - start
    zero.save(candidate, out / f"{name}.npz")
    metrics = zero.play(
        candidate,
        out / f"{name}.bin",
        val["seed"],
        val["games"],
        val["simulations"],
        batch,
    )
    metrics["fit_seconds"] = round(seconds, 2)
    selfplay.write(out / f"{name}.json", metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generation", type=zero.positive, required=True)
    parser.add_argument(
        "--steps", type=zero.positive, nargs="+", default=[1200, 4800, 12000]
    )
    parser.add_argument(
        "--policy-seed",
        type=int,
        help="Also test the raw policy on 4,096 different deals starting at this seed.",
    )
    args = parser.parse_args()
    compare(
        args.run,
        args.output,
        args.generation,
        sorted(set(args.steps)),
        args.policy_seed,
    )
