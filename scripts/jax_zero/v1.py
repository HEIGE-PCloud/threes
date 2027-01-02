"""Open-ended Transformer training, with generation-boundary recovery."""

import argparse
import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import (
    attention,
    budget,
    fast_inference,
    fast_tree,
    game,
    learn,
    network,
    rollout,
    training_search,
)
from . import scale_trial as scale
from . import v1_eval as ev
from . import v1_metrics as metrics
from . import v1_stream as streams
from .v1_eval import save

AGE = 432000
UPDATES = 48000
GAMES = 2048
HOLD = 21
BATCH = 8192
SIMULATIONS = 256
SEED = 801000000
WINDOW = 20
CHECKSUM = "c0b1230ca28a6e9050294745b5fce7429a1f809a8e470027be6572ea85b356d5"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def folder(root, g):
    return root / f"gen-{g:04}"


def live(root, g, phase, **extra):
    save(
        root / "live.json",
        {"generation": g, "phase": phase, "time": time.time(), **extra},
    )


def replay(root, source, g):
    pools = []
    hold = []
    for i in range(g - WINDOW + 1, g + 1):
        if i <= 0:
            rows = learn.read(source / f"gen-{396 + i:04}" / "self.bin")
        else:
            with streams.compressed(folder(root, i) / "replay.zst", False) as f:
                rows = streams.get(f)
                hold.append(streams.get(f))
        if (rows[:, 31] == 1).sum() != GAMES:
            raise ValueError("replay boundary")
        pools.append(rows)
    return pools, hold


def self_play_settings(inference, tree):
    """Pin experimental choices on resume. Preserve the baseline settings file."""
    info = {"simulations": SIMULATIONS}
    if isinstance(tree, training_search.Plan):
        if inference != "baseline":
            raise ValueError("staged search expects native inference")
        return tree.settings(BATCH, SIMULATIONS)
    if inference != "baseline":
        info["inference"] = inference
    if tree != "baseline":
        info["tree"] = tree
    if tree == rollout.DISCOUNT_TREE:
        info["discount_schedule"] = game.discount_settings()
    if tree in rollout.ENDGAME_TREES:
        from .root_trial import ENDGAME_STAGES

        info["tiers"] = [
            {"tile": 3 << (rank - 3), "simulations": stop}
            for rank, stop in ENDGAME_STAGES
        ]
    if tree in rollout.MIXED_TREES:
        fast = rollout.FAST_SIMULATIONS
        full = rollout.full_lanes(BATCH)
        info.update(
            simulations=fast + (SIMULATIONS - fast) * full / BATCH,
            fast_simulations=fast,
            full_simulations=SIMULATIONS,
            full_lanes=full,
            policy_labels="all",
        )
    return info


def search_counts(decisions, extended):
    """Convert cumulative counts into disjoint budgets for newly searched moves."""
    higher = 0
    counts = {}
    for stop, n in sorted(extended.items(), reverse=True):
        counts[str(stop)] = n - higher
        higher = n
    counts[str(SIMULATIONS)] = decisions - higher
    if min(counts.values()) < 0:
        raise ValueError("inconsistent search counts")
    mean = sum(int(k) * n for k, n in counts.items()) / decisions
    return {"search_counts": counts, "mean_simulations": mean}


def collect(
    root,
    g,
    stream,
    model,
    out,
    *,
    inference="baseline",
    tree="baseline",
    train_games=None,
    held_games=None,
):
    train_games = GAMES if train_games is None else train_games
    held_games = HOLD if held_games is None else held_games
    total = train_games + held_games
    if min(train_games, held_games) <= 0:
        raise ValueError("expected positive train and holdout game counts")
    start = time.monotonic()
    begin = stream.history.tick
    if inference != "baseline":
        model = network.Inference(model, inference)
    settings = self_play_settings(inference, tree)
    extended_counts = {tier["simulations"]: 0 for tier in settings.get("tiers", [])}
    budget = {}
    while len(stream.ready) < total:
        extended = stream.advance(model, g - 1, simulations=SIMULATIONS, tree=tree)
        elapsed = time.monotonic() - start
        decisions = BATCH * (stream.history.tick - begin)
        if tree in rollout.ENDGAME_TREES:
            for stop in extended_counts:
                extended_counts[stop] += extended[stop]
            budget = search_counts(decisions, extended_counts)
        live(
            root,
            g,
            "Self-play",
            done=len(stream.ready),
            total=total,
            seconds=elapsed,
            decisions=decisions,
            rate=decisions / elapsed,
            tick=stream.history.tick,
            **(
                {"discount_schedule": settings["discount_schedule"]}
                if tree == rollout.DISCOUNT_TREE
                else {}
            ),
            **budget,
        )
    episodes = [stream.ready.popleft() for _ in range(total)]
    # Choose whole games across the entire completion interval.
    held = set(np.random.default_rng(SEED + g).choice(total, held_games, replace=False))
    games = np.array(
        [
            [
                e.game_id,
                len(e.rows),
                e.rows[-1, 32],
                e.rows[-1, 30],
                e.first_version,
                e.last_version,
                int(i in held),
            ]
            for i, e in enumerate(episodes)
        ],
        dtype="int64",
    )
    if len(set(games[:, 0])) != len(games):
        raise ValueError("duplicate episode")
    np.save(out / "episodes.npy", games)
    train = np.concatenate([e.rows for i, e in enumerate(episodes) if i not in held])
    hold = np.concatenate([e.rows for i, e in enumerate(episodes) if i in held])
    if tree == rollout.DISCOUNT_TREE:
        # This also handles complete games queued before the checkpoint and
        # unfinished games whose prefixes were played by the previous actor.
        train = learn.relabel(train, train_games, game.GAIN_DISCOUNT, tiered=True)
        hold = learn.relabel(hold, held_games, game.GAIN_DISCOUNT, tiered=True)
    games = games[games[:, 6] == 0]
    result = ev.summary(games[:, :4])
    elapsed = time.monotonic() - start
    result.update(
        seconds=elapsed,
        **settings,
        **budget,
        discount=network.discount(model),
        decisions=BATCH * (stream.history.tick - begin),
        first_version=int(games[:, 4].min()),
        last_version=int(games[:, 5].max()),
        version_counts={
            str(v): int(sum(games[:, 4] == v)) for v in np.unique(games[:, 4])
        },
        mixed_games=int(sum(games[:, 4] != games[:, 5])),
        pending=len(stream.ready),
        held_out=held_games,
    )
    result["decisions_per_second"] = result["decisions"] / elapsed
    print(g, "self-play", result, flush=True)
    live(root, g, "Saving replay")
    with streams.compressed(out / "replay.zst", True) as f:
        streams.put(f, train, hold)
    return result, train, hold


def packed(pools, minimum=50331648):
    count = sum(map(len, pools))
    size = max(minimum, ((count + 4194303) // 4194304) * 4194304)
    boards, other = budget.pack(pools, size)
    idx = np.random.default_rng(331).choice(count, metrics.SIZE, replace=False)
    probe = np.concatenate([boards[idx], other[idx]], axis=1)
    return count, probe, jax.device_put((boards, other))


def optimizer_age(initial_age, generation, steps=UPDATES, switch_after=0):
    """Count old 48k rounds separately without resetting the LR or Adam clock."""
    previous = min(generation, switch_after)
    return initial_age + previous * UPDATES + (generation - previous) * steps


def fit(
    root,
    g,
    state,
    pools,
    held,
    *,
    initial_age=AGE,
    score_weight=None,
    lr_scale=None,
    seed=SEED + 1,
    minimum=50331648,
    steps=UPDATES,
    switch_after=0,
    resume_init=False,
):
    initializing = g == 0
    start_age = (
        0 if initializing else optimizer_age(initial_age, g - 1, steps, switch_after)
    )
    updates = optimizer_age(initial_age, g, steps, switch_after) - start_age
    if updates <= 0 or updates % scale.INTERVAL:
        raise ValueError("invalid update count")
    if int(state[-1]) != start_age:
        raise ValueError("unexpected optimizer age before fit")
    started = time.monotonic()
    live(root, g, "Preparing replay")
    count, probe, (boards, other) = packed(pools, minimum)
    curve = []
    elapsed = previous = 0.0
    marker = root / "initial-fit.json"
    if resume_init:
        if not initializing:
            raise ValueError("only the initial fit may resume within a generation")
        if marker.exists():
            info = read(marker)
            saved = root / f"initial-{info['step']}.npz"
            if digest(saved) != info["sha256"]:
                raise ValueError("corrupt initialization checkpoint")
            state = trial.restore(saved, state)
            curve = info["curve"]
            elapsed = previous = info["seconds"]
            if (
                int(state[-1]) != info["step"]
                or int(state[-1]) > updates
                or [r["updates"] for r in curve]
                != list(range(1000, int(state[-1]) + 1, 1000))
            ):
                raise ValueError("incorrect initialization age")
    for end in range(1000 * (len(curve) + 1), updates + 1, 1000):
        state, stats = scale.block(
            state,
            boards,
            other,
            jax.random.key(seed),
            bf16=True,
            online=not initializing,
            score_weight=score_weight,
            initial_age=initial_age,
            lr_scale=None if initializing else lr_scale,
            valid_rows=count,
        )
        stats = np.asarray(stats)
        if not np.isfinite(stats).all() or int(state[-1]) != start_age + end:
            raise FloatingPointError("optimizer state")
        measured = metrics.losses(
            state[3], held[:8192], score_weight if score_weight is not None else 1.0
        )
        row = {
            "updates": end,
            "loss": float(stats[:, 0].mean()),
            "norm": float(stats[:, 1].mean()),
            "clipped": float((stats[:, 1] > 1).mean()),
            "lr": float(stats[-1, 2]),
            "fixed": measured["total"],
        }
        if "mse" in measured:
            row.update(fixed_mse=measured["mse"], fixed_policy=measured["policy"])
        curve.append(row)
        elapsed = previous + time.monotonic() - started
        if resume_init and (end % 24000 == 0 or end == updates):
            saved = root / f"initial-{end}.npz"
            trial.save(saved, state)
            save(
                marker,
                {
                    "step": end,
                    "sha256": digest(saved),
                    "seconds": elapsed,
                    "curve": curve,
                },
            )
            # Keep two completed fits. Publish the new marker before retiring any file.
            if end > 48000:
                (root / f"initial-{end - 48000}.npz").unlink(missing_ok=True)
        live(
            root,
            g,
            "Initialization" if initializing else "Training",
            done=end,
            total=updates,
            seconds=elapsed,
            rate=end / elapsed,
            curve=curve,
        )
        if end % 6000 == 0:
            print(g, end, row, flush=True)
    return state, curve, probe, count, elapsed


def validate(root, g, state, probe, held, recent, audit, out, *, score_weight=1.0):
    start = time.monotonic()
    live(root, g, "Loss and search probes" if audit is not None else "Held-out loss")
    diag = metrics.evaluate(state, probe, held, recent, audit, score_weight)
    w = attention.mixed(state[3])

    def report(_, turn, n, count):
        live(
            root,
            g,
            "Validation",
            done=n,
            total=count,
            tick=turn,
            seconds=time.monotonic() - start,
        )

    games = ev.play(w, 0, 2048, report)
    np.save(out / "validation.npy", games)
    info = ev.summary(games) | {
        "seconds": time.monotonic() - start,
        "simulations": 0,
        "seed": ev.SEED,
        "legacy_mean": float(games[:512, 2].mean()),
    }
    return diag, info


def checkpoint(root, g, out, state, stream, row, progress):
    start = time.monotonic()
    live(root, g, "Saving checkpoint")
    trial.save(out / "state.npz", state)
    trial.save(out / "model.npz", state[3])
    if stream is not None:
        with streams.compressed(out / "stream.zst", True) as f:
            stream.write(f)
    row["checkpoint_seconds"] = time.monotonic() - start
    row["cycle_seconds"] = time.time() - row["started"]
    row["finished"] = time.time()
    score = row["validation"]["mean_score"]
    if score > progress.get("best_mean", -1):
        progress.update(best=g, best_mean=score)
    progress.update(
        latest=g,
        games=progress.get("games", 0) + row.get("self_play", {}).get("games", 0),
        steps=int(state[-1]),
        positions=progress.get("positions", 0)
        + row.get("self_play", {}).get("positions", 0),
    )
    save(out / "metrics.json", row)
    save(out / "progress.json", progress)
    save(out / "hashes.json", {p.name: digest(p) for p in out.iterdir()})
    out.rename(folder(root, g))
    save(root / "progress.json", progress)
    print("published", g, score, row["cycle_seconds"], flush=True)


def prune(root, g):
    # Keep the last two live snapshots, plus the most recent 25-generation
    # snapshot, its entire replay and a grace interval for laptop transfer.
    if g >= 2 and (g - 2) % 25:
        (folder(root, g - 2) / "stream.zst").unlink(missing_ok=True)
    if g >= 50:
        (folder(root, g - 50) / "stream.zst").unlink(missing_ok=True)
    if g > 70:
        (folder(root, g - 70) / "replay.zst").unlink(missing_ok=True)
    if g > 100 and (root / "backup.json").is_file():
        backed = read(root / "backup.json")["generation"]
        for old in range(max(1, g - 120), min(g - 99, backed + 1)):
            if old % 25:
                (folder(root, old) / "state.npz").unlink(missing_ok=True)


def restore(root, initial):
    if not folder(root, 0).exists():
        if digest(initial) != CHECKSUM:
            raise ValueError("wrong starting state")
        state = trial.restore(initial, scale.initial(trial.init(ev.NAME, 402)))
        if int(state[-1]) != AGE:
            raise ValueError("age mismatch")
        return {}, state, streams.Games(SEED, BATCH)
    return load_checkpoint(root, scale.initial(trial.init(ev.NAME, 402)), AGE)


def load_checkpoint(
    root, template, initial_age, *, steps=UPDATES, switch_after=0, gamma=0.995
):
    progress = (
        read(root / "progress.json")
        if (root / "progress.json").exists()
        else {"latest": 0}
    )
    g = progress["latest"]
    while folder(root, g + 1).exists():
        g += 1
    prev = folder(root, g)
    for name, sha in read(prev / "hashes.json").items():
        if digest(prev / name) != sha:
            raise ValueError(f"corrupt checkpoint {g} {name}")
    progress = read(prev / "progress.json")
    if progress["latest"] != g:
        raise ValueError("generation mismatch")
    state = trial.restore(prev / "state.npz", template)
    expected = optimizer_age(initial_age, g, steps, switch_after)
    if int(state[-1]) != expected or progress["steps"] != expected:
        raise ValueError("age mismatch")
    with streams.compressed(prev / "stream.zst", False) as f:
        stream = streams.Games.read(f, gamma=gamma)
    save(root / "progress.json", progress)
    return progress, state, stream


def stage(root):
    out = root / "staging"
    if out.exists():
        out.rename(root / f"incomplete-{time.time_ns()}")
    out.mkdir()
    return out


def run(args):
    root, src = args.run, args.source
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    inference = getattr(args, "inference", "baseline")
    tree = getattr(args, "tree", "baseline")
    settings = {
        "architecture": ev.NAME,
        "parameters": 268126,
        "discount": 0.995,
        **self_play_settings(inference, tree),
        "games": GAMES,
        "extra": HOLD,
        "steps": UPDATES,
        "seed": SEED,
        "batch": BATCH,
        "train_batch": 2048,
        "validation_games": 2048,
        "validation_simulations": 0,
        "validation_seed": ev.SEED,
        "continuous": True,
        "forever": True,
        "window": WINDOW,
        "precision": "BF16",
        "ema": 0.999,
        "initial_age": AGE,
        "initial_sha256": CHECKSUM,
        "commit": args.commit,
        "jax": jax.__version__,
    }
    cfg = root / "settings.json"
    if cfg.exists() and read(cfg) != settings:
        raise ValueError("settings mismatch")
    save(cfg, settings)
    progress, state, stream = restore(root, args.initial)
    g = progress.get("latest", 0)
    live(root, g, "Restoring replay")
    pools, hold = replay(root, src, g)
    fixed = metrics.fixed(src)
    audit = metrics.audit(src)
    if not progress:
        out = stage(root)
        start = time.time()
        count, probe, device = packed(pools)
        del device
        diag, validation = validate(root, 0, state, probe, fixed, None, audit, out)
        row = {
            "generation": 0,
            "started": start,
            "updates": 0,
            "validation": validation,
            "diagnostics": diag,
            "learning_rate": float(scale.online_rate(AGE)),
            "replay_rows": count,
            "training_seconds": 0,
        }
        checkpoint(root, 0, out, state, stream, row, progress)
    while True:
        if (root / "STOP").exists():
            live(root, g, "Stopped")
            break
        if shutil.disk_usage(root).free < 2 * 1024**3:
            raise OSError("less than 2 GiB free")
        g += 1
        out = stage(root)
        row = {"generation": g, "started": time.time(), "updates": UPDATES}
        current, train, unseen = collect(
            root,
            g,
            stream,
            attention.mixed(state[3]),
            out,
            inference=inference,
            tree=tree,
        )
        pools = (pools + [train])[-WINDOW:]
        hold = (hold + [unseen])[-WINDOW:]
        state, curve, probe, count, elapsed = fit(root, g, state, pools, fixed)
        recent = metrics.sample(np.concatenate(hold), metrics.SIZE, SEED + g)
        diag, validation = validate(root, g, state, probe, fixed, recent, audit, out)
        row.update(
            self_play=current,
            validation=validation,
            diagnostics=diag,
            curve=curve,
            training_seconds=elapsed,
            learning_rate=curve[-1]["lr"],
            last_loss=curve[-1]["loss"],
            replay_rows=count,
            online_fraction=sum(map(len, pools[-min(WINDOW, g) :])) / count,
        )
        checkpoint(root, g, out, state, stream, row, progress)
        prune(root, g)
        if g <= 5:
            save(
                root / f"pilot-{g}.json",
                {
                    "generation": g,
                    "finite": True,
                    "optimizer_age": progress["steps"],
                    "new_replay_fraction": row["online_fraction"],
                    "validation": validation["mean_score"],
                },
            )


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    for field in ("run", "source", "initial"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument(
        "--inference",
        choices=("baseline", *fast_inference.VARIANTS),
        default="baseline",
        help="self-play inference only (default: baseline)",
    )
    parser.add_argument(
        "--tree",
        choices=("baseline", *fast_tree.VARIANTS, *rollout.MIXED_TREES),
        default="baseline",
        help="self-play only. Mixed budgets use 64 or 256 simulations and train on all labels",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except BaseException as exc:
            save(args.run / "failure.json", {"error": str(exc), "time": time.time()})
            raise
