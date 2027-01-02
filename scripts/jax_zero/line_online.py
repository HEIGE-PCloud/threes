"""Continue the 384k Swipe-Line checkpoint with fresh games in a new run."""

import argparse
import fcntl
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import (
    game,
    learn,
    line_actor,
    line_bootstrap,
    line_million,
    line_model,
    line_train,
    rollout,
    v1,
)
from . import scale_trial as scale
from . import v1_metrics as metrics
from . import v1_stream as streams

AGE = 384000
SEED = 1801000000
FIT_SEED = 71003001
WINDOW = line_million.LAST - line_million.FIRST + 1
MODEL = line_million.MODELS["large"]
CHECKSUM = "36c85eb8e6180432a06eab9b850891dd50ef97ed684ce661a114d9fd3241019f"
V8_GENERATION = 12
V8_MANIFEST = "4ff0e9c81628c1c4cf482dd0632c6c2447b30cf3392edfd1f060add8e9fa163f"
V2_GENERATION = 20
V2_MANIFEST = "c91589e85aeea9c75586a79ff25a259acf6d5fa653bcab2e1d82ba456788c2d4"
V4_GENERATION = 31
V4_MANIFEST = "75362fedddf3bf8fff0e50dcaf9d93aba6a75700eaf6cbb2467b3410bae385d6"


def settings(commit):
    return line_train.settings(commit) | {
        "architecture": "swipe-line-v2",
        "parameters": 1003963,
        "model": MODEL,
        "actor": line_actor.settings("baseline", MODEL["depth"]),
        "initial_age": AGE,
        "window": WINDOW,
        "seed": SEED,
        "fit_seed": FIT_SEED,
        "model_seed": line_million.SEED,
        "manifest_sha256": line_million.MANIFEST,
        "initial_sha256": CHECKSUM,
        "online_lr_scale": 4.0,
    }


def v4_settings(commit):
    return settings(commit) | {
        "architecture": "swipe-line-v4",
        "steps": 12000,
        "switch_after": V2_GENERATION,
        "parent_sha256": V2_MANIFEST,
    }


def v5_settings(commit):
    # The optimizer changed cadence at Gen 20. Collection changes at Gen 31.
    return v4_settings(commit) | {
        "architecture": "swipe-line-v5",
        "group_switch_after": V4_GENERATION,
        "v4_sha256": V4_MANIFEST,
        "games": 2 * v1.GAMES,
        "extra": 2 * v1.HOLD,
        "window": 4,
        "replay_keep": 8,
    }


def v6_settings(commit):
    cfg = v5_settings(commit)
    for key in (
        "initial_sha256",
        "switch_after",
        "parent_sha256",
        "group_switch_after",
        "v4_sha256",
    ):
        del cfg[key]
    return cfg | {
        "architecture": "swipe-line-v6",
        "parameters": 994786,
        "model": MODEL | {"scalar_score": True},
        "actor": line_actor.settings("baseline", MODEL["depth"], scalar=True),
        "discount": 1.0,
        "score_weight": 1.0,
        "score_loss": "mse",
        "initial_fit_seed": line_million.SEED + 1,
        "initial_groups": [line_million.FIRST, line_million.LAST],
    }


def v7_settings(commit):
    cfg = v6_settings(commit)
    return cfg | {
        "architecture": "swipe-line-v7",
        "parameters": 1025570,
        "model": cfg["model"] | {"policy_hidden": 64, "value_hidden": 128},
        "games": v1.GAMES,
        "extra": v1.HOLD,
        "window": 20,
        "replay_keep": 24,
    }


def v8_settings(commit):
    cfg = v7_settings(commit)
    return cfg | {
        "architecture": "swipe-line-v8",
        "model": cfg["model"] | {"discounted_gain": True},
        "actor": line_actor.settings(
            "baseline", MODEL["depth"], scalar=True, gain=True
        ),
        "discount": game.GAIN_DISCOUNT,
    }


def v9_settings(commit, *, endgame_after=None, discount_after=None):
    config = v8_settings(commit) | {
        "architecture": "swipe-line-v9",
        "scaled_after": V8_GENERATION,
        "v8_sha256": V8_MANIFEST,
        "actor": line_actor.settings(
            "root-scaled", MODEL["depth"], scalar=True, gain=True
        ),
    }
    if endgame_after is not None:
        if type(endgame_after) is not int or endgame_after < V8_GENERATION:
            raise ValueError("invalid V9 endgame boundary")
        config["endgame"] = {
            "after_generation": endgame_after,
            **v1.self_play_settings("baseline", rollout.ENDGAME_TREE),
        }
    if discount_after is not None:
        if (
            type(discount_after) is not int
            or endgame_after is None
            or discount_after < max(endgame_after, config["window"])
        ):
            raise ValueError("expected V9 with full online replay and tiered search")
        config["discount_schedule"] = {
            "after_generation": discount_after,
            **game.discount_settings(),
        }
    return config


def completed(config, latest):
    old = min(latest, config.get("group_switch_after", 0))
    return (
        old * v1.GAMES + (latest - old) * config["games"],
        old * v1.HOLD + (latest - old) * config["extra"],
    )


def restore(root, initial, config):
    if "discount_schedule" in config:
        boundary = config["discount_schedule"]["after_generation"]
        if v1.read(root / "progress.json")["latest"] < boundary:
            raise ValueError("missing V9 discount boundary checkpoint")
    if "endgame" in config:
        boundary = config["endgame"]["after_generation"]
        if v1.read(root / "progress.json")["latest"] < boundary:
            raise ValueError("missing V9 endgame boundary checkpoint")
    if "scaled_after" in config:
        boundary = config["scaled_after"]
        parent = v1.folder(root, boundary)
        if (
            not v1.folder(root, 0).is_dir()
            or not (parent / "hashes.json").is_file()
            or v1.digest(parent / "hashes.json") != config["v8_sha256"]
            or v1.read(root / "progress.json")["latest"] < boundary
        ):
            raise ValueError("expected V8 Gen 12 history")
    switch = config.get("switch_after", 0)
    if switch:
        parent = v1.folder(root, switch)
        if (
            not v1.folder(root, 0).is_dir()
            or v1.digest(parent / "hashes.json") != config["parent_sha256"]
            or v1.read(root / "progress.json")["latest"] < switch
        ):
            raise ValueError("expected V2 Gen 20 history")
    if "group_switch_after" in config:
        boundary = config["group_switch_after"]
        if (
            v1.read(root / "progress.json")["latest"] < boundary
            or v1.digest(v1.folder(root, boundary) / "hashes.json")
            != config["v4_sha256"]
        ):
            raise ValueError("expected V4 Gen 31 history")
    template = scale.initial(
        line_model.initialize(config["model_seed"], **config["model"])
    )
    if sum(x.size for x in jax.tree.leaves(template[0])) != config["parameters"]:
        raise ValueError("unexpected model size")
    if v1.folder(root, 0).exists():
        progress, state, stream = v1.load_checkpoint(
            root,
            template,
            AGE,
            steps=config["steps"],
            switch_after=switch,
            gamma=config["discount"],
        )
        games, held = completed(config, progress["latest"])
        expected = SEED + v1.BATCH + games + held
        if (
            progress["games"] != games
            or len(stream.stream.ids) != v1.BATCH
            or int(stream.stream.next_id) != expected + len(stream.ready)
        ):
            raise ValueError("actor boundary mismatch")
        return progress, state, stream
    if config["model"].get("scalar_score"):
        if (root / "progress.json").exists() or initial is not None:
            raise ValueError("final-score training needs a fresh run or its own Gen 0")
        return {}, template, streams.Games(SEED, v1.BATCH, gamma=config["discount"])
    if (root / "progress.json").exists() or v1.digest(initial) != CHECKSUM:
        raise ValueError("missing or incorrect initial checkpoint")
    state = trial.restore(initial, template)
    if int(state[-1]) != AGE:
        raise ValueError("wrong offline optimizer age")
    return {}, state, streams.Games(SEED, v1.BATCH)


def replay_groups(latest, size, boundary):
    """Pair adjacent V4 groups until four full V5 rounds have replaced them."""
    if not boundary:
        return [(i,) for i in range(max(1, latest - size + 1), latest + 1)]
    if latest < boundary:
        raise ValueError("missing V4 history")
    old = max(0, size - (latest - boundary))
    pairs = [(i, i + 1) for i in range(boundary - 2 * old + 1, boundary, 2)]
    return pairs + [
        (i,) for i in range(max(boundary + 1, latest - size + 1), latest + 1)
    ]


def paired_source(groups, size):
    """Use the newest eight 2,048-game source groups in four chronological pairs."""
    if len(groups) < 2 * size:
        raise ValueError("incomplete initial groups")
    return [
        np.concatenate(groups[i : i + 2])
        for i in range(len(groups) - 2 * size, len(groups), 2)
    ]


def online_source(groups, config):
    """Select the warm-start replay window identically on launch and restore."""
    size = config["window"]
    if config["games"] == 2 * v1.GAMES:
        return paired_source(groups, size)
    if config["games"] != v1.GAMES or len(groups) < size:
        raise ValueError("invalid initialization groups")
    return groups[-size:]


def replay_targets(rows, count, generation, schedule):
    """Verify the stored objective before deriving the active in-memory targets."""
    stored_tiered = schedule is not None and generation > schedule["after_generation"]
    line_train.check_gain(rows, tiered=stored_tiered)
    if schedule is not None and not stored_tiered:
        rows = learn.relabel(rows, count, game.GAIN_DISCOUNT, tiered=True)
        line_train.check_gain(rows, tiered=True)
    return rows


def window(root, source, latest, config=None):
    def status(_, generation):
        v1.live(root, latest + 1, "Verifying replay", source_generation=generation)

    config = settings("") if config is None else config
    size = config["window"]
    boundary = config.get("group_switch_after", 0)
    schedule = config.get("discount_schedule")
    pools, held = line_million.groups(source, status)
    if config["model"].get("discounted_gain"):
        for train, valid in zip(pools, held, strict=True):
            line_train.check_gain(train)
            line_train.check_gain(valid)
    # Fixed positions must be relabelled BEFORE sampling breaks up the games.
    # V9's switch requires a full online window, so source training rows drop out.
    if schedule is not None:
        held = [
            learn.relabel(valid, v1.HOLD, game.GAIN_DISCOUNT, tiered=True)
            for valid in held
        ]
    fixed = metrics.sample(np.concatenate(held), metrics.SIZE, line_million.SEED)
    # The initial fit and fixed holdout always see all 30 source groups.
    if config["model"].get("scalar_score"):
        if latest < 0:
            return pools, held, fixed
        pools, held = online_source(pools, config), online_source(held, config)
    # Match the held-out window used by uninterrupted training after a restart.
    pools, held = pools[latest:], held[latest:]
    seen = set()

    def read_group(i):
        path = v1.folder(root, i)
        checks = v1.read(path / "hashes.json")
        for file in line_bootstrap.FILES:
            if v1.digest(path / file) != checks[file]:
                raise ValueError(f"corrupt replay {i} {file}")
        with streams.compressed(path / "replay.zst", False) as stream:
            train, valid = streams.get(stream), streams.get(stream)
        line_train.check_group(
            path,
            i,
            train,
            valid,
            seen,
            SEED,
            games=v1.GAMES if i <= boundary else config["games"],
            extra=v1.HOLD if i <= boundary else config["extra"],
        )
        if config["model"].get("discounted_gain"):
            train = replay_targets(train, config["games"], i, schedule)
            valid = replay_targets(valid, config["extra"], i, schedule)
        return train, valid

    for group in replay_groups(latest, size, boundary):
        train, valid = zip(*(read_group(i) for i in group))
        pools.append(train[0] if len(group) == 1 else np.concatenate(train))
        held.append(valid[0] if len(group) == 1 else np.concatenate(valid))
    if len(pools) != size or len(held) != size:
        raise ValueError("incomplete rolling replay")
    return pools, held, fixed


def publish_initial(root, state, stream, pools, fixed, progress):
    # Validate exactly the offline weights, without another optimizer update.
    start = time.time()
    out = v1.stage(root)
    count = sum(map(len, pools))
    indices = np.random.default_rng(331).choice(count, metrics.SIZE, replace=False)
    probe = []
    for pool in pools:
        probe.append(pool[indices[(indices >= 0) & (indices < len(pool))]])
        indices -= len(pool)
    diag, validation = v1.validate(
        root,
        0,
        state,
        np.concatenate(probe),
        fixed,
        fixed,
        None,
        out,
        score_weight=line_train.WEIGHT,
    )
    row = {
        "generation": 0,
        "started": start,
        "updates": 0,
        "validation": validation,
        "diagnostics": diag,
        "curve": [],
        "training_seconds": 0.0,
        "learning_rate": float(scale.rate(AGE)),
        "last_loss": None,
        "replay_rows": count,
        "online_fraction": 0.0,
    }
    v1.checkpoint(root, 0, out, state, stream, row, progress)


def initialize_score(root, config, state, stream, pools, fixed, progress):
    """Fit from random weights, preserving the full Adam and EMA state for Gen 1."""
    started = time.time()
    state, curve, probe, count, seconds = v1.fit(
        root,
        0,
        state,
        pools,
        fixed,
        initial_age=config["initial_age"],
        score_weight=config["score_weight"],
        seed=config["initial_fit_seed"],
        resume_init=True,
    )
    out = v1.stage(root)
    diag, validation = v1.validate(
        root,
        0,
        state,
        probe,
        fixed,
        None,
        None,
        out,
        score_weight=config["score_weight"],
    )
    row = {
        "generation": 0,
        "started": started,
        "updates": config["initial_age"],
        "validation": validation,
        "diagnostics": diag,
        "curve": curve,
        "training_seconds": seconds,
        "learning_rate": curve[-1]["lr"],
        "last_loss": curve[-1]["loss"],
        "replay_rows": count,
        "online_fraction": 0.0,
    }
    v1.checkpoint(root, 0, out, state, stream, row, progress)
    return state


def run(
    root,
    source,
    initial,
    commit,
    *,
    v4=False,
    v5=False,
    v6=False,
    v7=False,
    v8=False,
    v9=False,
):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    scalar = v6 or v7 or v8 or v9
    if scalar != (initial is None):
        raise ValueError("provide an initial checkpoint only for V2, V4 and V5")
    path = root / "settings.json"
    if v9:
        pinned = v1.read(path) if path.exists() else {}
        config = v9_settings(
            commit,
            endgame_after=pinned.get("endgame", {}).get("after_generation"),
            discount_after=pinned.get("discount_schedule", {}).get("after_generation"),
        )
    elif v8:
        config = v8_settings(commit)
    elif v7:
        config = v7_settings(commit)
    elif v6:
        config = v6_settings(commit)
    else:
        config = (v5_settings if v5 else v4_settings if v4 else settings)(commit)
    if path.exists() and v1.read(path) != config:
        raise ValueError("settings mismatch")
    v1.save(path, config)
    line_actor.prepare(
        root,
        variant="root-scaled" if v9 else "base",
        passes=MODEL["depth"],
        scalar=scalar,
        gain=v8 or v9,
    )
    progress, state, stream = restore(root, initial, config)
    print(
        "Restored optimizer step",
        int(state[-1]),
        "updates per round",
        config["steps"],
        "active games",
        len(stream.stream.ids),
        "pending",
        len(stream.ready),
        flush=True,
    )
    pools, held, fixed = window(
        root, source, progress.get("latest", -1 if scalar else 0), config
    )
    if not progress and scalar:
        if (root / "STOP").exists():
            v1.live(root, 0, "Stopped")
            return
        state = initialize_score(root, config, state, stream, pools, fixed, progress)
        pools, held = online_source(pools, config), online_source(held, config)
    elif not progress:
        publish_initial(root, state, stream, pools, fixed, progress)
    line_train.train(
        root,
        config,
        progress,
        state,
        stream,
        pools,
        held,
        fixed,
        minimum=line_train.MIN_ROWS
        if v7 or v8 or v9
        else (8 if v5 or v6 else 26) * 4194304,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("initial", type=Path, nargs="?")
    p.add_argument("--commit", required=True)
    version = p.add_mutually_exclusive_group()
    version.add_argument(
        "--v4", action="store_true", help="Continue V2 Gen 20 with 12k updates"
    )
    version.add_argument(
        "--v5",
        action="store_true",
        help="Continue V4 Gen 31 with four 4,096-game groups",
    )
    version.add_argument(
        "--v6",
        action="store_true",
        help="Fit the five-output model on original V1 replay, then continue online",
    )
    version.add_argument(
        "--v7",
        action="store_true",
        help="Train nonlinear policy and value heads with 20 groups of 2,048 games",
    )
    version.add_argument(
        "--v8",
        action="store_true",
        help="Use normalized discounted gains with CNN-style search",
    )
    version.add_argument(
        "--v9",
        action="store_true",
        help="Continue V8 Gen 12 with root-scaled PUCT and the same value objective",
    )
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(
                a.run,
                a.source,
                a.initial,
                a.commit,
                v4=a.v4,
                v5=a.v5,
                v6=a.v6,
                v7=a.v7,
                v8=a.v8,
                v9=a.v9,
            )
        except BaseException as exc:
            v1.save(a.run / "failure.json", {"error": str(exc), "time": time.time()})
            raise
