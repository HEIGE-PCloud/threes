"""Frozen, resumable Swipe-Line evaluation with a fixed deal list and no exploration."""

import argparse
import fcntl
import time
from functools import partial
from pathlib import Path

import jax
import numpy as np

from . import (
    architecture_trial,
    game,
    line_actor,
    line_corrections,
    line_model,
    line_online,
    line_sync,
    rollout,
    root_trial,
    search,
    v1,
    v1_eval,
)

CHUNK = 8
RANKS = (12, 13, 14, 15)


@partial(jax.jit, static_argnames=("simulations", "method", "tiered_discount"))
def play(stream, model, simulations, method="baseline", *, tiered_discount=False):
    planner = None
    if method != "baseline":
        planner = partial(
            root_trial.run, method=method, tiered_discount=tiered_discount
        )
    elif tiered_discount:
        planner = partial(search.search, tiered_discount=True)

    def step(s, _):
        return rollout.advance(
            s, model, simulations, 0.995, False, refill=False, frozen_search=planner
        )

    return jax.lax.scan(step, stream, None, length=CHUNK)


def consume(games, first, lanes, events, tick):
    """Log each deal through its first terminal move, ignoring padding."""
    live = np.flatnonzero(lanes >= 0)
    idx = lanes[live]
    if len(np.unique(idx)) != len(idx) or (games[idx, 1] != 0).any():
        raise ValueError("duplicate or completed game")
    if not (events.ids[:, live] == games[idx, 0]).all():
        raise ValueError("deal changed")
    policy = events.rows[:, live, 26:30]
    if not np.allclose(policy.sum(2), 1) or np.any(
        policy[events.rows[:, live, 22:26] < 0]
    ):
        raise ValueError("invalid search distribution")
    ended = events.done[:, live]
    finished = ended.any(0)
    end = np.where(finished, ended.argmax(0), CHUNK - 1)
    reached = events.rank[:, live, None] >= np.array(RANKS)
    for j in range(len(RANKS)):
        hit = reached[:, :, j]
        take = (first[idx, j] == 0) & hit.any(0) & (hit.argmax(0) <= end)
        first[idx[take], j] = tick + hit.argmax(0)[take] + 1
    slot, t = live[finished], end[finished]
    done = lanes[slot]
    games[done, 1] = tick + t + 1
    games[done, 2] = events.points[t, slot]
    games[done, 3] = events.rank[t, slot]
    lanes[slot] = -1


def pack(stream, lanes):
    keep = np.flatnonzero(lanes >= 0)
    if 0 < len(keep) <= 256 and len(lanes) > 256:
        stream = line_sync.subset(stream, np.resize(keep, 256).astype("i"))
        lanes = np.pad(lanes[keep], (0, 256 - len(keep)), constant_values=-1)
    return stream, lanes


def save_chunk(path, stream, lanes, events):
    # A completed file holds both the input trajectories and next public states.
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        lanes=lanes,
        stream_ids=stream.ids,
        next_id=stream.next_id,
        **stream.states._asdict(),
        **events._asdict(),
    )
    tmp.replace(path)


def load_chunk(path, lanes):
    with np.load(path) as a:
        np.testing.assert_array_equal(a["lanes"], lanes)
        state = game.State(*(a[k] for k in game.State._fields))
        stream = rollout.Stream(a["stream_ids"], state, a["next_id"])
        events = rollout.Step(*(a[k] for k in rollout.Step._fields))
    return jax.device_put(stream), events


def load_actor(root, gen, config):
    """V7 and V8 have the same tensor shapes but different value units and keys."""
    version = config["architecture"]
    if version in ("swipe-line-v7", "swipe-line-v8", "swipe-line-v9"):
        settings = {
            "swipe-line-v7": line_online.v7_settings,
            "swipe-line-v8": line_online.v8_settings,
            "swipe-line-v9": line_online.v9_settings,
        }[version]
        expected = settings(config["commit"])
        for key in ("actor", "model", "discount", "parameters"):
            if config[key] != expected[key]:
                raise ValueError(f"unexpected {version} {key}")
        template = line_model.initialize(0, **config["model"])
        path = line_corrections.checked(v1.folder(root, gen), "model.npz")
        return architecture_trial.restore(path, template)
    if (
        config["actor"] != line_actor.settings("baseline", 6)
        or config["discount"] != 0.995
    ):
        raise ValueError("different model or search configuration")
    return line_corrections.checkpoint(root, gen)


def run(root, gen, out, seed, count, sims, revision, method=None):
    if jax.default_backend() != "gpu":
        raise RuntimeError("expected a GPU")
    if count < 1 or sims < 0 or seed < 0 or seed + count + 31 >= 2**32:
        raise ValueError("invalid budget or game range")
    config = v1.read(root / "settings.json")
    if method is None:
        method = (
            "scaled"
            if sims and config["architecture"] == "swipe-line-v9"
            else "baseline"
        )
    weights = load_actor(root, gen, config)
    net = line_actor.model(weights, 6)
    width = ((count + 31) // 32) * 32
    settings = {
        "generation": gen,
        "sha256": v1.digest(v1.folder(root, gen) / "model.npz"),
        "seed": seed,
        "games": count,
        "simulations": sims,
        "exploration_noise": False,
        "sample_moves": False,
        "actor": config["actor"] | {"batch": width, "search": {"simulations": sims}},
        "revision": revision,
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "precision": "bf16",
        "parameters": sum(x.size for x in jax.tree.leaves(weights)),
    }
    if config["architecture"] in ("swipe-line-v7", "swipe-line-v8", "swipe-line-v9"):
        settings.update(
            architecture=config["architecture"], discount=config["discount"]
        )
    plan = config.get("discount_schedule")
    tiered = plan is not None and gen > plan["after_generation"]
    if tiered:
        if plan != {
            "after_generation": plan["after_generation"],
            **game.discount_settings(),
        }:
            raise ValueError("unrecognized checkpoint discount schedule")
        settings["discount_schedule"] = plan
    if method != "baseline":
        settings["root_method"] = method
        settings["policy"] = (
            "visits" if method in root_trial.SCALED else "finalist_softmax"
        )
        if method == "full-tree":
            settings["scale_gain_at_all_depths"] = True
    dest = out / "settings.json"
    if dest.exists() and v1.read(dest) != settings:
        raise ValueError("different benchmark settings")
    v1_eval.save(dest, settings)
    chunks = out / "chunks"
    chunks.mkdir(exist_ok=True)
    stream = rollout.start(np.uint32(seed), width)
    lanes = np.pad(np.arange(count), (0, width - count), constant_values=-1)
    games = np.zeros((count, 4), np.int64)
    games[:, 0] = seed + np.arange(count)
    first = np.zeros((count, 4), np.int32)
    tick = 0
    started = time.time()
    seconds = 0.0

    def progress(phase):
        n = int((games[:, 1] > 0).sum())
        status = {
            "phase": phase,
            "time": time.time(),
            "started": started,
            "seconds": seconds,
            "tick": tick,
            "finished": n,
            "games": count,
            "width": len(lanes),
            "decisions": int(games[:, 1].sum()) + tick * (count - n),
            "reached": (first > 0).sum(0).tolist(),
        }
        v1_eval.save(out / "live.json", status)
        print(status, flush=True)

    progress("Starting")
    while (lanes >= 0).any():
        dest = chunks / f"{tick:06d}.npz"
        begin = time.monotonic()
        if dest.exists():
            stream, events = load_chunk(dest, lanes)
        else:
            next_stream, events = jax.device_get(
                play(stream, net, sims, method, tiered_discount=tiered)
            )
            save_chunk(dest, next_stream, lanes, events)
            stream = jax.device_put(next_stream)
        consume(games, first, lanes, events, tick)
        stream, lanes = pack(stream, lanes)
        tick += CHUNK
        seconds += time.monotonic() - begin
        progress("Evaluating")
    np.testing.assert_array_equal(first > 0, games[:, 3, None] >= np.array(RANKS))
    if np.any(first > games[:, 1, None]) or np.any(games[:, 1] == 0):
        raise ValueError("incomplete results")
    np.savetxt(
        out / "games.csv",
        np.column_stack((games, first)),
        delimiter=",",
        fmt="%d",
        header="id,moves,score,rank,first_1536,first_3072,first_6144,first_12288",
        comments="",
    )
    report = v1_eval.summary(games) | {
        "settings": settings,
        "seconds": seconds,
        "csv_sha256": v1.digest(out / "games.csv"),
    }
    v1_eval.save(out / "report.json", report)
    progress("Complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("generation", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--seed", type=int, default=791400000)
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--simulations", type=int, default=1024)
    p.add_argument("--method", choices=("baseline", *root_trial.METHODS), default=None)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    with (a.output / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            a.root,
            a.generation,
            a.output,
            a.seed,
            a.games,
            a.simulations,
            a.revision,
            a.method,
        )
