"""Run from the repository root with python -m scripts.jax_zero."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import jax
import numpy as np

from . import actor, learn, network, rollout


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")
    tmp.replace(path)


def play(args, weights, gamma, seed, games, simulations, explore, path):
    start = time.perf_counter()
    episodes = rollout.episodes(
        weights, gamma, seed, games, args.batch, simulations, args.chunk, explore
    )
    return record(
        path, (rows for _, rows in episodes), games, simulations, gamma, start
    ) | {"seed": seed}


def record(path, episodes, games, simulations, gamma, start):
    scores = []
    ranks = []
    positions = 0
    tmp = path.with_suffix(".partial") if path is not None else None
    with tmp.open("xb") if tmp else nullcontext() as f:
        if f:
            f.write(learn.HEADER)
        for rows in episodes:
            if f:
                rows.astype("<f4", copy=False).tofile(f)
            positions += len(rows)
            ranks.append(rows[-1, 30])
            if len(ranks) % 512 == 0:
                label = path.stem if path is not None else "validation"
                print(
                    f"{label} games={len(ranks)}/{games} elapsed={time.perf_counter() - start:.1f}s",
                    flush=True,
                )
            scores.append(int(rows[-1, 32]))
    if len(scores) != games:
        raise ValueError(f"expected {games} games, got {len(scores)}")
    if tmp:
        tmp.replace(path)
    elapsed = time.perf_counter() - start
    reached = [int((np.asarray(ranks) >= r).sum()) for r in range(12, 16)]
    return {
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


def collect(producer, folder, args, gamma, *, replay_path=None):
    start = time.perf_counter()
    versions = []

    def rows():
        for game in producer.take():
            versions.append((game.game_id, game.first_version, game.last_version))
            yield game.rows

    result = record(
        replay_path or folder / "self.bin",
        rows(),
        args.games,
        args.simulations,
        gamma,
        start,
    )
    if replay_path is not None:
        (folder / "self.bin").symlink_to(replay_path)
    ids = np.asarray(versions, dtype=np.uint32)
    np.save(folder / "episodes.npy", ids)
    # Collection overlaps the last update and validation. Only report wait
    # time here, since the completed games may span multiple weight versions.
    result.pop("decisions_per_second")
    result["first_version"] = int(ids[:, 1].min())
    result["last_version"] = int(ids[:, 2].max())
    result["mixed_games"] = int((ids[:, 1] != ids[:, 2]).sum())
    return result


def previous_run(args, parser):
    source = args.from_run.resolve()
    old = json.loads((source / "settings.json").read_text())
    progress = json.loads((source / "progress.json").read_text())
    if old.get("continuous") or not args.continuous or args.model:
        parser.error(
            "--from-run imports a fixed run into --continuous, without --model"
        )
    if not 0 < progress["latest"] < args.rounds:
        parser.error("--rounds must exceed the last validated generation")
    for key in ("validation_seed", "validation_games", "validation_simulations"):
        if getattr(args, key) != old[key]:
            parser.error(f"validation mismatch for {key}")
    args.model = source / f"gen-{progress['latest']:04}" / "model.npz"
    args.seed = old["seed"] + progress["games"]
    args.previous = progress
    args.previous_games = old["games"]
    args.from_run = source


def warm_start(args, weights, gamma, window):
    """Fit a fresh architecture from recent completed self-play, without resuming."""
    src = args.warm_start_replay
    latest = json.loads((src / "progress.json").read_text())["latest"]
    files = []
    remaining = window.games
    for i in range(latest, 0, -1):
        folder = src / f"gen-{i:04}"
        path = folder / "self.bin"
        if not path.is_file():
            break
        metrics = json.loads((folder / "metrics.json").read_text())
        count = metrics["self_play"]["games"]
        files.append((path, count))
        remaining -= count
        if remaining <= 0:
            break
    if not files:
        raise ValueError("no completed self-play available for initialization")
    start = time.perf_counter()
    print(f"Relabeling {len(files)} replay files at discount={gamma}", flush=True)
    for path, count in reversed(files):
        window.add(path, count, discount=gamma)
    pools, n = window.device()
    print(f"Warm start rows={n} updates={args.warm_start_steps}", flush=True)
    weights, stats = learn.train(
        weights,
        pools,
        jax.random.fold_in(jax.random.key(args.seed), 0x5741524D),
        0.0004,
        args.train_batch,
        args.warm_start_steps,
        n,
    )
    stats = np.asarray(stats)
    del pools
    if not np.isfinite(stats).all():
        raise FloatingPointError("nonfinite warm start")
    folder = args.output / "warm-start"
    folder.mkdir()
    network.save(folder / "model.npz", weights, gamma)
    m = {
        "first_generation": latest - len(files) + 1,
        "last_generation": latest,
        "games": sum(count for _, count in window.pools),
        "positions": n,
        "updates": args.warm_start_steps,
        "discount": gamma,
        "first_loss": float(stats[0, 0]),
        "last_loss": float(stats[-1, 0]),
        "seconds": time.perf_counter() - start,
    }
    write(folder / "metrics.json", m)
    print(f"Warm start {json.dumps(m)}", flush=True)
    return weights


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

    previous = getattr(args, "previous", {"latest": 0, "games": 0, "steps": 0})
    offset = previous["latest"]
    window = learn.Window(args.window * args.games) if args.continuous else None
    best = None
    if args.warm_start_replay:
        weights = warm_start(args, weights, gamma, window)
    if args.from_run:
        index = previous["best"]
        report = json.loads(
            (args.from_run / f"gen-{index:04}" / "metrics.json").read_text()
        )
        v = report["validation"]
        best = ((v["wins"], v["mean_score"]), index)
        for j in range(
            max(1, offset - (window.games - 1) // args.previous_games), offset + 1
        ):
            folder = args.from_run / f"gen-{j:04}"
            if (folder / "self.bin").exists():
                window.add(folder / "self.bin", args.previous_games)
        if not window.pools:
            raise ValueError("no prior replay is available")
    limit = (args.rounds - offset) * args.games
    context = (
        actor.Actor(args, weights, offset, gamma, limit)
        if args.continuous
        else nullcontext()
    )
    with context as producer:
        generations(args, weights, gamma, previous, best, window, producer)


def fit(args, weights, pools, valid_rows, seed, lr):
    weights, stats = learn.train(
        weights,
        pools,
        jax.random.key(seed),
        lr,
        args.train_batch,
        args.steps,
        valid_rows,
        start_fraction=getattr(args, "start_fraction", 1.0),
    )
    stats = np.asarray(stats)
    if not np.isfinite(stats).all():
        raise FloatingPointError("nonfinite loss or gradient")
    return weights, float(stats[-1, 0])


def generations(
    args, weights, gamma, previous, best, window, producer, *, after_cycle=None
):
    root = args.output
    history = []
    scratch = getattr(args, "replay_scratch", None)
    offset = previous["latest"]
    for i in range(offset + 1, args.rounds + 1):
        cycle_start = time.perf_counter()
        folder = root / f"gen-{i:04}"
        folder.mkdir()
        print(f"generation={i} self-play games={args.games}", flush=True)
        number = i - offset
        seed = args.seed + (number - 1) * args.games
        current = (
            collect(
                producer,
                folder,
                args,
                gamma,
                replay_path=(scratch / f"{i}.bin" if scratch else None),
            )
            if producer
            else play(
                args,
                weights,
                gamma,
                seed,
                args.games,
                args.simulations,
                True,
                folder / "self.bin",
            )
        )
        print(f"generation={i} self_play={json.dumps(current)}", flush=True)
        print(f"generation={i} training steps={args.steps}", flush=True)
        lr = 0.0004 / (1 + (i - 1) / 24) ** 0.5
        t = time.perf_counter()
        valid_rows = None
        if producer:
            window.add(folder / "self.bin", args.games)
            pools, valid_rows = window.device()
        else:
            history.append(folder / "self.bin")
            history = history[-args.window :]
            pools = tuple(jax.device_put(learn.read(path)) for path in history)
        weights, last_loss = fit(args, weights, pools, valid_rows, seed, lr)
        del pools
        training = time.perf_counter() - t
        network.save(folder / "model.npz", weights, gamma)
        if producer:
            producer.publish(i, weights)
        print(
            f"generation={i} trained seconds={training:.1f} loss={last_loss:.5f} validating",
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
            folder / "validation.bin"
            if not getattr(args, "forever", False)
            and i % getattr(args, "validation_interval", 1) == 0
            else None,
        )
        metrics = {
            "generation": i,
            "updates": args.steps,
            "learning_rate": lr,
            "training_seconds": training,
            "cycle_seconds": time.perf_counter() - cycle_start,
            "replay_rows": valid_rows,
            "last_loss": last_loss,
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
                "games": previous["games"] + number * args.games,
                "steps": previous["steps"] + number * args.steps,
            },
        )
        # Remove only this run's expired self-play data, after validated checkpoint.
        local_count = i - getattr(args, "replay_offset", offset)
        if args.prune_replay and local_count > args.window:
            expired = i - args.window
            (root / f"gen-{expired:04}" / "self.bin").unlink()
            if scratch:
                (scratch / f"{expired}.bin").unlink()
        print(
            f"generation={i} best={best[1]} validation={json.dumps(validation)}",
            flush=True,
        )
        if after_cycle is not None:
            after_cycle(metrics)
    return weights, best


def retrain(args):
    """Change replay history while holding the incoming stream and validation fixed."""
    source = args.source.resolve()
    config = json.loads((source / "settings.json").read_text())
    parent = config.get("previous", {}).get("latest", 0)
    first = args.start + 2 - args.window
    if not config.get("continuous") or config.get("command") != "train":
        raise ValueError("expected a continuous training run")
    if args.start <= parent or first <= parent or args.end <= args.start:
        raise ValueError(
            "need a starting checkpoint and full windows within the stream"
        )
    if args.end > json.loads((source / "progress.json").read_text())["latest"]:
        raise ValueError("end generation has not finished validation")

    for name in ("batch", "chunk", "steps", "train_batch", "games"):
        setattr(args, name, config[name])
    weights, gamma = network.load(source / f"gen-{args.start:04}" / "model.npz")
    window = learn.Window(args.window * args.games)
    # Check that the source still retains every requested collection before training.
    inputs = {}
    for i in range(first, args.end + 1):
        folder = source / f"gen-{i:04}"
        metrics = json.loads((folder / "metrics.json").read_text())
        path = folder / "self.bin"
        if not path.is_file() or metrics["self_play"]["games"] != args.games:
            raise ValueError(f"missing or inconsistent replay: {path}")
        inputs[i] = (path, metrics)

    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "settings.json",
        vars(args) | {"source": source, "device": str(jax.devices()[0])},
    )
    for i, (path, baseline) in inputs.items():
        window.add(path, args.games)
        if i <= args.start:
            continue
        folder = args.output / f"gen-{i:04}"
        folder.mkdir()
        seed = config["seed"] + (i - parent - 1) * args.games
        lr = baseline["learning_rate"]
        t = time.perf_counter()
        pools, n = window.device()
        weights, loss = fit(args, weights, pools, n, seed, lr)
        del pools
        elapsed = time.perf_counter() - t
        network.save(folder / "model.npz", weights, gamma)
        print(f"generation={i} rows={n} loss={loss:.5f} validating", flush=True)
        v = baseline["validation"]
        validation = play(
            args,
            weights,
            gamma,
            v["seed"],
            v["games"],
            v["simulations"],
            False,
            folder / "validation.bin",
        )
        metrics = {
            "generation": i,
            "updates": args.steps,
            "learning_rate": lr,
            "training_seed": seed,
            "training_seconds": elapsed,
            "replay_rows": n,
            "last_loss": loss,
            "validation": validation,
            "baseline_validation": v,
        }
        write(folder / "metrics.json", metrics)
        write(args.output / "progress.json", {"latest": i})
        print(json.dumps(metrics), flush=True)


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
            p.add_argument(
                "--continuous",
                action="store_true",
                help="keep parallel lanes alive across updates, record --games completions per update",
            )
            p.add_argument(
                "--from-run",
                type=Path,
                help="continue numbering, weights and replay from an existing fixed run",
            )
            p.add_argument(
                "--discount", type=float, help="discount for a fresh CNN (default 0.98)"
            )
            p.add_argument(
                "--warm-start-replay",
                type=Path,
                help="fit a new CNN on relabeled recent self-play from this run",
            )
            p.add_argument("--warm-start-steps", type=positive, default=24000)
            p.add_argument("--rounds", type=positive, default=1)
            p.add_argument("--steps", type=positive, default=1200)
            p.add_argument("--window", type=positive, default=6)
            p.add_argument("--train-batch", type=positive, default=2048)
            p.add_argument("--validation-games", type=positive, default=64)
            p.add_argument("--validation-seed", type=int, default=30000000)
            p.add_argument("--validation-simulations", type=int, default=32)
    p = modes.add_parser(
        "retrain", help="compare replay windows on saved continuous self-play"
    )
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--start", type=positive, required=True, help="initial checkpoint number"
    )
    p.add_argument(
        "--end", type=positive, required=True, help="last generation to retrain"
    )
    p.add_argument("--window", type=positive, required=True)
    p.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.require_gpu and jax.default_backend() != "gpu":
        parser.error(f"expected GPU, got {jax.devices()}")
    if args.command == "retrain":
        return retrain(args)
    if getattr(args, "from_run", None):
        previous_run(args, parser)
    if min(args.simulations, getattr(args, "validation_simulations", 0)) < 0:
        parser.error("simulation budgets must be nonnegative")
    if (
        not 0 <= args.seed < 2**32
        or args.seed
        + getattr(args, "games", 1) * getattr(args, "rounds", 1)
        + args.batch * (args.chunk + 1)
        >= 2**32
    ):
        parser.error("game seeds must fit in uint32")
    if args.command == "train":
        if args.discount is not None and (args.model or not 0 <= args.discount <= 1):
            parser.error("--discount requires a fresh model and a value in [0, 1]")
        if args.warm_start_replay:
            if not args.continuous or args.model:
                parser.error("--warm-start-replay requires a fresh continuous run")
            args.warm_start_replay = args.warm_start_replay.resolve()
        if not args.continuous and args.train_batch < min(args.rounds, args.window):
            parser.error("training batch must cover the replay window")
        if not 0 <= args.validation_seed < 2**32 - args.validation_games:
            parser.error("validation seeds must fit in uint32")
    print(
        f"device={jax.devices()[0]} jax={jax.__version__} batch={args.batch} simulations={args.simulations}",
        flush=True,
    )
    if args.model:
        weights, gamma = network.load(args.model)
    else:
        weights = network.initialize(args.seed, args.architecture or "cnn")
        gamma = args.discount if getattr(args, "discount", None) is not None else 0.98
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
