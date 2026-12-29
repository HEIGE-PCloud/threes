# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Train score search on fresh normal games, starting from random weights."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import zero


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def ranking(result):
    # Prioritize actual wins. Below the win threshold, score gives a signal
    # every game and avoids choosing checkpoints on a single rare merge.
    return result["wins"], result["mean_score"]


def search_budget(base, increase, generation):
    if increase and generation >= increase[0]:
        return increase[1]
    return base


def resume_settings(directory, settings):
    manifest = directory / "settings.json"
    original = json.loads(manifest.read_text())
    if original == settings:
        return
    # Search changes affect the replay. A fit change may reuse complete
    # self-play, but must never reinterpret an existing checkpoint.
    changes = {
        k: settings[k]
        for k in ("increase_at", "steps_at")
        if k in settings and k not in original
    }
    if not changes or settings != {**original, **changes}:
        raise ValueError("resume requires the same settings or a new future budget")
    for key, (start, _) in changes.items():
        files = ["model.npz", "metrics.json"]
        if key == "increase_at":
            files.extend(["self.bin", "self.partial"])
        for folder in directory.glob("gen-*"):
            if int(folder.name[4:]) >= start and any(
                (folder / name).exists() for name in files
            ):
                raise ValueError(f"cannot apply {key} to existing work")
    write(manifest, settings)


def update_budget(settings, generation):
    return search_budget(settings["steps"], settings.get("steps_at"), generation)


def distill(args, model):
    """Initialize once from a completed teacher generation. No validation data."""
    checkpoint = args.output / "initial.npz"
    if checkpoint.exists():
        return zero.load(checkpoint)
    folder = Path(args.distill_from)
    report = json.loads((folder / "metrics.json").read_text())
    last = report["generation"]
    teacher = zero.load(folder / "model.npz")
    # Reserve the teacher generation for diagnostics. Use preceding games
    # at the same search budget, never validation or partial replays.
    sources = []
    for j in range(last - 1, max(0, last - 1 - args.window), -1):
        gen = folder.parent / f"gen-{j:04}"
        meta = json.loads((gen / "metrics.json").read_text())["self_play"]
        if meta["simulations"] != report["self_play"]["simulations"]:
            break
        sources.append(gen / "self.bin")
    if not sources:
        raise ValueError("need an earlier completed replay at this search budget")
    replay = [(path, 1 / len(sources)) for path in sources]
    print(f"distilling from {folder} on {len(sources)} replay files", flush=True)
    student = zero.fit(model, replay, args.steps, args.seed, 0.0004, teacher=teacher)
    zero.save(student, checkpoint)
    return student


def train(args):
    directory = args.output
    settings = {
        k: v
        for k, v in vars(args).items()
        if k not in ("output", "rounds", "resume", "pipeline")
    }
    if not args.distill_from:
        settings.pop("distill_from")
    if args.architecture == "mlp":
        settings.pop("architecture")
    if args.discount == zero.DEFAULT_DISCOUNT:
        settings.pop("discount")
    if not args.final_score:
        settings.pop("final_score")  # compatible with the first discounted runs
    for key in ("increase_at", "steps_at"):
        if not settings[key]:
            settings.pop(key)
    settings["format"] = 1
    manifest = directory / "settings.json"
    if args.resume:
        resume_settings(directory, settings)
    else:
        directory.mkdir(parents=True)
        write(manifest, settings)

    def generation(i):
        return directory / f"gen-{i:04}"

    completed = 0
    total_steps = 0
    best = None
    while (generation(completed + 1) / "metrics.json").exists():
        completed += 1
        report = json.loads((generation(completed) / "metrics.json").read_text())
        total_steps = report["total_steps"]
        if best is None or ranking(report["validation"]) > ranking(best["validation"]):
            best = report
    if completed:
        model = zero.load(generation(completed) / "model.npz")
        if (
            not model.score
            or model.architecture != args.architecture
            or args.final_score != model.final_score
            or args.discount != model.discount
        ):
            raise ValueError("wrong checkpoint type")
    else:
        model = (
            zero.initialize_cnn(args.seed)
            if args.architecture == "cnn"
            else zero.initialize(args.seed, score=True)
        )
        model.final_score = args.final_score
        model.discount = args.discount

    print(
        f"device={mx.default_device()} architecture={model.architecture} parameters={sum(p.size for p in model.weights)} completed={completed} rounds={args.rounds}",
        flush=True,
    )
    if args.distill_from and not completed:
        model = distill(args, model)
    for i in range(completed + 1, args.rounds + 1):
        gen = generation(i)
        gen.mkdir(exist_ok=args.resume)
        seed = args.seed + (i - 1) * args.games
        updates = update_budget(settings, i)
        budget = search_budget(args.simulations, args.increase_at, i)
        print(
            f"generation={i} seed={seed} self_play_sims={budget} validation_sims={args.simulations} pipeline={args.pipeline} updates={updates}",
            flush=True,
        )

        def sample(
            name, start, games, explore, simulations, *, folder=gen, player=model
        ):
            path = folder / (name + ".bin")
            if args.resume:
                path.with_suffix(".partial").unlink(missing_ok=True)
                if path.exists() and explore:
                    rows = zero.read(path, score=True)
                    ends = rows[rows[:, 31] == 1, 30]
                    if len(ends) != games:
                        raise ValueError(f"incomplete replay in {path}")
                    return {
                        "games": games,
                        "seed": start,
                        "positions": len(rows),
                        "simulations": simulations,
                        "reached": [
                            int((ends >= rank).sum()) for rank in range(12, 16)
                        ],
                        "reused": True,
                        "reward": "final" if player.final_score else "discounted",
                        "discount": 1.0 if player.final_score else player.discount,
                        **zero.score_metrics(rows),
                    }
                # An interrupted generation is trained again before validation.
                path.unlink(missing_ok=True)
            return zero.play(
                player,
                path,
                start,
                games,
                simulations,
                args.batch,
                explore=explore,
                pipeline=explore and args.pipeline,
            )

        history = range(max(1, i - args.window + 1), i + 1)
        current = sample("self", seed, args.games, True, budget)
        replay = [(generation(j) / "self.bin", 1 / len(history)) for j in history]
        lr = 0.0004 / (1 + (i - 1) / 24) ** 0.5
        candidate = zero.fit(model, replay, updates, seed, lr)
        total_steps += updates
        zero.save(candidate, gen / "model.npz")
        validation = sample(
            "validation",
            args.validation_seed,
            args.validation_games,
            False,
            args.simulations,
            player=candidate,
        )
        report = {
            "generation": i,
            "learning_rate": lr,
            "updates": updates,
            "self_play": current,
            "validation": validation,
            "total_games": i * args.games,
            "total_steps": total_steps,
        }
        if best is None or ranking(validation) > ranking(best["validation"]):
            best = report
        write(gen / "metrics.json", report)
        write(
            directory / "progress.json",
            {
                "latest": i,
                "best": best["generation"],
                "games": i * args.games,
                "steps": total_steps,
            },
        )
        print(
            f"complete={i} best={best['generation']} games={i * args.games} steps={total_steps}",
            flush=True,
        )
        model = candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--distill-from",
        help="Initialize the CNN once from a completed discounted generation directory",
    )
    parser.add_argument("--architecture", choices=("mlp", "cnn"))
    parser.add_argument("--rounds", type=zero.positive, default=128)
    parser.add_argument("--games", type=zero.positive, default=2048)
    parser.add_argument(
        "--steps",
        type=zero.positive,
        help="Updates per generation (default 12000 for new runs)",
    )
    parser.add_argument(
        "--steps-at",
        nargs=2,
        type=zero.positive,
        metavar=("GENERATION", "UPDATES"),
        help="Increase updates for this and subsequent generations. Resume remembers this change.",
    )
    parser.add_argument("--batch", type=zero.positive, default=2048)
    parser.add_argument("--window", type=zero.positive, default=6)
    parser.add_argument("--simulations", type=zero.positive, default=32)
    parser.add_argument(
        "--increase-at",
        nargs=2,
        type=zero.positive,
        metavar=("GENERATION", "SIMULATIONS"),
        help="Increase self-play simulations starting at this generation. Validation keeps --simulations.",
    )
    parser.add_argument("--seed", type=int, default=20000000)
    parser.add_argument("--validation-seed", type=int, default=30000000)
    parser.add_argument("--validation-games", type=zero.positive, default=512)
    objective = parser.add_mutually_exclusive_group()
    objective.add_argument(
        "--discount",
        type=zero.discount_factor,
        help="Discount for score gains in a new run (default 0.98)",
    )
    objective.add_argument(
        "--final-score",
        action="store_true",
        help="Use the expected final score for search, with no discounting",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Overlap Rust search and MLX inference during self-play. Validation stays synchronous.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    saved = (
        json.loads((args.output / "settings.json").read_text()) if args.resume else {}
    )
    if args.architecture is None:
        args.architecture = saved.get("architecture", "mlp")
    if args.distill_from is None:
        args.distill_from = saved.get("distill_from")
    if args.distill_from and (args.architecture != "cnn" or args.final_score):
        parser.error("distillation requires a discounted CNN")
    if args.discount is None:
        args.discount = saved.get("discount", zero.DEFAULT_DISCOUNT)
    if args.steps is None:
        args.steps = saved.get("steps", 12000)
    if args.steps_at is None:
        args.steps_at = saved.get("steps_at")
    if args.steps_at and args.steps_at[1] <= args.steps:
        parser.error("the new update budget must exceed --steps")
    if args.simulations < 4 or args.window > 2048:
        parser.error("need at least 4 simulations and at most 2048 replay generations")
    if args.increase_at and args.increase_at[1] <= args.simulations:
        parser.error("the new self-play budget must exceed --simulations")
    end = args.seed + args.rounds * args.games
    val_end = args.validation_seed + args.validation_games
    if min(args.seed, args.validation_seed) < 0 or max(end, val_end) > 2**64:
        parser.error("seeds must fit in u64")
    if args.seed < val_end and args.validation_seed < end:
        parser.error("training and validation seeds overlap")
    if mx.default_device() != mx.gpu:
        raise RuntimeError("self-play training requires the MLX GPU backend")
    train(args)


if __name__ == "__main__":
    main()
