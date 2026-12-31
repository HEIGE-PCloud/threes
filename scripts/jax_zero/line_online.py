"""Continue the 384k Swipe-Line checkpoint with fresh games in a new run."""

import argparse
import fcntl
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import line_actor, line_bootstrap, line_million, line_model, line_train, v1
from . import scale_trial as scale
from . import v1_metrics as metrics
from . import v1_stream as streams

AGE = 384000
SEED = 1801000000
FIT_SEED = 71003001
WINDOW = line_million.LAST - line_million.FIRST + 1
MODEL = line_million.MODELS["large"]
CHECKSUM = "36c85eb8e6180432a06eab9b850891dd50ef97ed684ce661a114d9fd3241019f"
V2_GENERATION = 20
V2_MANIFEST = "c91589e85aeea9c75586a79ff25a259acf6d5fa653bcab2e1d82ba456788c2d4"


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


def restore(root, initial, config):
    switch = config.get("switch_after", 0)
    if switch:
        parent = v1.folder(root, switch)
        if (
            not v1.folder(root, 0).is_dir()
            or v1.digest(parent / "hashes.json") != config["parent_sha256"]
            or v1.read(root / "progress.json")["latest"] < switch
        ):
            raise ValueError("expected V2 Gen 20 history")
    template = scale.initial(line_model.initialize(line_million.SEED, **MODEL))
    if sum(x.size for x in jax.tree.leaves(template[0])) != 1003963:
        raise ValueError("unexpected model size")
    if v1.folder(root, 0).exists():
        progress, state, stream = v1.load_checkpoint(
            root, template, AGE, steps=config["steps"], switch_after=switch
        )
        expected = SEED + v1.BATCH + progress["latest"] * (v1.GAMES + v1.HOLD)
        if len(stream.stream.ids) != v1.BATCH or int(
            stream.stream.next_id
        ) != expected + len(stream.ready):
            raise ValueError("actor boundary mismatch")
        return progress, state, stream
    if (root / "progress.json").exists() or v1.digest(initial) != CHECKSUM:
        raise ValueError("missing or incorrect initial checkpoint")
    state = trial.restore(initial, template)
    if int(state[-1]) != AGE:
        raise ValueError("wrong offline optimizer age")
    return {}, state, streams.Games(SEED, v1.BATCH)


def window(root, source, latest):
    def status(_, generation):
        v1.live(root, latest + 1, "Verifying replay", source_generation=generation)

    pools, held = line_million.groups(source, status)
    fixed = metrics.sample(np.concatenate(held), metrics.SIZE, line_million.SEED)
    # Match the held-out window used by uninterrupted training after a restart.
    pools, held = pools[latest:], held[latest:]
    seen = set()
    for i in range(max(1, latest - WINDOW + 1), latest + 1):
        path = v1.folder(root, i)
        checks = v1.read(path / "hashes.json")
        for file in line_bootstrap.FILES:
            if v1.digest(path / file) != checks[file]:
                raise ValueError(f"corrupt replay {i} {file}")
        with streams.compressed(path / "replay.zst", False) as stream:
            train, valid = streams.get(stream), streams.get(stream)
        line_train.check_group(path, i, train, valid, seen, SEED)
        pools.append(train)
        held.append(valid)
    if len(pools) != WINDOW or len(held) != WINDOW:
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


def run(root, source, initial, commit, *, v4=False):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    config = v4_settings(commit) if v4 else settings(commit)
    path = root / "settings.json"
    if path.exists() and v1.read(path) != config:
        raise ValueError("settings mismatch")
    v1.save(path, config)
    line_actor.prepare(root, variant="base", passes=MODEL["depth"])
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
    pools, held, fixed = window(root, source, progress.get("latest", 0))
    if not progress:
        publish_initial(root, state, stream, pools, fixed, progress)
    line_train.train(
        root, config, progress, state, stream, pools, held, fixed, minimum=26 * 4194304
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("initial", type=Path)
    p.add_argument("--commit", required=True)
    p.add_argument(
        "--v4", action="store_true", help="Continue V2 Gen 20 with 12k updates"
    )
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(a.run, a.source, a.initial, a.commit, v4=a.v4)
        except BaseException as exc:
            v1.save(a.run / "failure.json", {"error": str(exc), "time": time.time()})
            raise
