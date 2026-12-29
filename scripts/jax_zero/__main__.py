"""Run from the repository root with python -m scripts.jax_zero."""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from . import learn, network, rollout


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")
    tmp.replace(path)


def play(args, weights, gamma, seed, games, simulations, explore, path):
    start = time.perf_counter()
    scores = []
    ranks = []
    positions = 0
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        f.write(learn.HEADER)
        for _, rows in rollout.episodes(
            weights, gamma, seed, games, args.batch, simulations, args.chunk, explore
        ):
            rows.astype("<f4", copy=False).tofile(f)
            positions += len(rows)
            ranks.append(rows[-1, 30])
            if len(ranks) % 512 == 0:
                print(
                    f"{path.stem} games={len(ranks)}/{games} elapsed={time.perf_counter() - start:.1f}s",
                    flush=True,
                )
            scores.append(int(rows[-1, 32]))
    tmp.replace(path)
    elapsed = time.perf_counter() - start
    reached = [int((np.asarray(ranks) >= r).sum()) for r in range(12, 16)]
    return {
        "seed": seed,
        "games": games,
        "simulations": simulations,
        "discount": gamma,
        "positions": positions,
        "seconds": elapsed,
        "decisions_per_second": positions / elapsed,
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "max_score": max(scores),
        "mean_moves": positions / games,
        "reached": reached,
        "wins": reached[-1],
    }


def run(args, weights, gamma):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    write(
        root / "settings.json",
        vars(args) | {"discount": gamma, "device": str(jax.devices()[0])},
    )
    if args.command == "evaluate":
        metrics = play(
            args,
            weights,
            gamma,
            args.seed,
            args.games,
            args.simulations,
            False,
            root / "validation.bin",
        )
        write(root / "metrics.json", metrics)
        print(json.dumps(metrics), flush=True)
        return

    history = []
    best = None
    for i in range(1, args.rounds + 1):
        folder = root / f"gen-{i:04}"
        folder.mkdir()
        print(f"generation={i} self-play games={args.games}", flush=True)
        seed = args.seed + (i - 1) * args.games
        current = play(
            args,
            weights,
            gamma,
            seed,
            args.games,
            args.simulations,
            True,
            folder / "self.bin",
        )
        print(f"generation={i} self_play={json.dumps(current)}", flush=True)
        print(f"generation={i} training steps={args.steps}", flush=True)
        history.append(folder / "self.bin")
        history = history[-args.window :]
        lr = 0.0004 / (1 + (i - 1) / 24) ** 0.5
        t = time.perf_counter()
        pools = tuple(jax.device_put(learn.read(path)) for path in history)
        weights, stats = learn.train(
            weights, pools, jax.random.key(seed), lr, args.train_batch, args.steps
        )
        stats = np.asarray(stats)
        del pools
        if not np.isfinite(stats).all():
            raise FloatingPointError("nonfinite loss or gradient")
        training = time.perf_counter() - t
        network.save(folder / "model.npz", weights, gamma)
        print(
            f"generation={i} trained seconds={training:.1f} loss={stats[-1, 0]:.5f} validating",
            flush=True,
        )
        validation = play(
            args,
            weights,
            gamma,
            args.validation_seed,
            args.validation_games,
            args.validation_simulations,
            False,
            folder / "validation.bin",
        )
        metrics = {
            "generation": i,
            "updates": args.steps,
            "learning_rate": lr,
            "training_seconds": training,
            "last_loss": float(stats[-1, 0]),
            "self_play": current,
            "validation": validation,
        }
        rank = (validation["wins"], validation["mean_score"])
        if best is None or rank > best[0]:
            best = (rank, i)
        write(folder / "metrics.json", metrics)
        write(
            root / "progress.json",
            {
                "latest": i,
                "best": best[1],
                "games": i * args.games,
                "steps": i * args.steps,
            },
        )
        # Remove only this run's expired self-play data, after validated checkpoint.
        if args.prune_replay and i > args.window:
            (root / f"gen-{i - args.window:04}" / "self.bin").unlink()
        print(
            f"generation={i} best={best[1]} validation={json.dumps(validation)}",
            flush=True,
        )


def positive(raw):
    n = int(raw)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for mode in ("benchmark", "evaluate", "train"):
        p = modes.add_parser(mode)
        p.add_argument(
            "--model", type=Path, help="discounted score CNN .npz (default: initialize)"
        )
        p.add_argument(
            "--architecture",
            choices=network.ARCHITECTURES,
            help="default: infer from model, or cnn",
        )
        p.add_argument("--seed", type=int, default=80000000)
        p.add_argument("--batch", type=positive, default=64, help="parallel game lanes")
        p.add_argument(
            "--chunk", type=positive, default=16, help="moves per compiled call"
        )
        p.add_argument("--simulations", type=int, default=32)
        p.add_argument("--require-gpu", action="store_true", help="refuse CPU fallback")
        if mode == "benchmark":
            p.add_argument("--repeats", type=positive, default=3)
            p.add_argument("--explore", action="store_true")
        else:
            p.add_argument("output", type=Path, help="new run directory")
            p.add_argument("--games", type=positive, default=64)
        if mode == "train":
            p.add_argument(
                "--prune-replay",
                action="store_true",
                help="retain only the active window of newly generated self-play files",
            )
            p.add_argument("--rounds", type=positive, default=1)
            p.add_argument("--steps", type=positive, default=1200)
            p.add_argument("--window", type=positive, default=6)
            p.add_argument("--train-batch", type=positive, default=2048)
            p.add_argument("--validation-games", type=positive, default=64)
            p.add_argument("--validation-seed", type=int, default=30000000)
            p.add_argument("--validation-simulations", type=int, default=32)
    args = parser.parse_args()
    if min(args.simulations, getattr(args, "validation_simulations", 0)) < 0:
        parser.error("simulation budgets must be nonnegative")
    if (
        not 0 <= args.seed < 2**32
        or args.seed + getattr(args, "games", 1) * getattr(args, "rounds", 1) >= 2**32
    ):
        parser.error("game seeds must fit in uint32")
    if args.command == "train":
        if args.train_batch < min(args.rounds, args.window):
            parser.error("training batch must cover the replay window")
        if not 0 <= args.validation_seed < 2**32 - args.validation_games:
            parser.error("validation seeds must fit in uint32")
    if args.require_gpu and jax.default_backend() != "gpu":
        parser.error(f"expected GPU, got {jax.devices()}")
    print(
        f"device={jax.devices()[0]} jax={jax.__version__} batch={args.batch} simulations={args.simulations}",
        flush=True,
    )
    weights, gamma = (
        network.load(args.model)
        if args.model
        else (network.initialize(args.seed, args.architecture or "cnn"), 0.98)
    )
    arch = network.architecture_of(weights)
    if args.architecture and args.architecture != arch:
        parser.error("checkpoint does not match requested architecture")
    args.architecture = arch
    args.parameters = sum(w.size for w in weights)
    print(f"architecture={arch} parameters={args.parameters}", flush=True)
    if args.command == "benchmark":
        print(
            json.dumps(
                rollout.benchmark(
                    weights,
                    gamma,
                    args.seed,
                    args.batch,
                    args.simulations,
                    args.chunk,
                    args.repeats,
                    args.explore,
                )
            )
        )
    else:
        run(args, weights, gamma)


if __name__ == "__main__":
    main()
