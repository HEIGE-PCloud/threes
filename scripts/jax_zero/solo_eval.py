"""Resumable V9 evaluation, exactly one active game and one search tree."""

import argparse
import csv
import fcntl
import json
import math
import os
import time
from pathlib import Path

import jax
import numpy as np
from jax import random

from . import game, root_trial, solo, v1, v1_eval

# Same deal and turn indexing as rollout.advance, disjoint from fixed validation.
SEED = 791400000
HEADER = [
    "id",
    "moves",
    "score",
    "rank",
    "first_1536",
    "first_3072",
    "first_6144",
    "first_12288",
]


@jax.jit
def opening(deal):
    return game.opening(random.fold_in(random.key(deal), 0))


def keys(deal, turn):
    return random.split(random.fold_in(random.key(deal), turn + 1))


@jax.jit
def search_key(deal, turn):
    return random.key_data(keys(deal, turn)[0])


@jax.jit
def advance(state, deal, action):
    # Only after search commits to a swipe do we draw the real outcome.
    legal, win, _ = game.actions(state.board)
    key = keys(deal, state.moves)[1]
    nxt, _ = game.transition(state, action, random.uniform(key, (5,)))
    return (
        nxt,
        game.observation(state, legal),
        win,
        game.score(nxt.board),
        game.terminal(nxt.board),
    )


def decide(player, state, deal, budget):
    hi, lo = np.asarray(search_key(deal, state.moves))
    host = jax.device_get(state)
    return player.choose(host, (int(hi) << 32) | int(lo), **budget)


def check_move(obs, win, decision, budget):
    a = decision["action"]
    visits = np.asarray(decision["visits"])
    if (
        a not in range(4)
        or obs[22 + a] != 0
        or visits.shape != (4,)
        or visits.dtype.kind not in "iu"
        or (visits < 0).any()
        or np.any(visits[obs[22:] < 0])
        or visits.sum() != decision["simulations"]
        or visits[a] != visits.max()
        or (win >= 0 and win != a)
    ):
        raise ValueError("invalid action or visits")
    forced = win >= 0 or (obs[22:] == 0).sum() == 1
    if not forced and (
        not visits.sum()
        or (budget.get("simulations") and visits.sum() != budget["simulations"])
    ):
        raise ValueError("wrong search budget")


def recover(path):
    """Ignore only an incomplete last write. Check every committed move on replay."""
    if not path.exists():
        return []
    with path.open("rb+") as file:
        records = []
        while line := file.readline():
            if not line.endswith(b"\n"):
                file.truncate(file.tell() - len(line))
                break
            records.append(json.loads(line))
    return records


def play(player, deal, budget, path, progress):
    saved = recover(path)
    key = np.uint32(deal)
    state = opening(key)
    first = np.zeros(4, dtype=int)
    moves = []
    with path.open("ab") as file:
        for turn in range(1, 20001):
            resumed = turn <= len(saved)
            if resumed:
                record = saved[turn - 1]
                decision = record["decision"]
            else:
                decision = decide(player, state, key, budget)
            state, obs, win, score, done = jax.device_get(
                advance(state, key, np.int32(decision["action"]))
            )
            check_move(obs, int(win), decision, budget)
            rank = int(state.board.max())
            first[(first == 0) & (rank >= np.arange(12, 16))] = turn
            expected = {
                "deal": deal,
                "turn": turn,
                "decision": decision,
                "observation": obs.tolist(),
                "score": int(score),
                "rank": rank,
                "done": bool(done),
            }
            if resumed:
                if record != expected or (done and turn != len(saved)):
                    raise ValueError(f"trace mismatch at {deal}/{turn}")
            else:
                line = (
                    json.dumps(expected, allow_nan=False, separators=(",", ":")) + "\n"
                )
                file.write(line.encode())
                file.flush()
                os.fsync(file.fileno())
                if turn == 1 or turn % 16 == 0 or done:
                    progress(expected)
            moves.append(decision)
            if done:
                return [deal, turn, int(score), rank, *first.tolist()], moves
    raise ValueError("game did not terminate")


def timing(moves):
    searched = [m for m in moves if m["simulations"]]

    def stats(field):
        data = [m[field] for m in searched]
        return (
            {
                "mean": float(np.mean(data)),
                "p50": float(np.median(data)),
                "p95": float(np.percentile(data, 95)),
                "max": max(data),
            }
            if data
            else None
        )

    return {
        "decisions": len(moves),
        "searched": len(searched),
        "forced": len(moves) - len(searched),
        "total_search_s": sum(m["seconds"] for m in moves),
        "search_s": stats("seconds"),
        "simulations": stats("simulations"),
        "evaluated_positions": stats("evaluated"),
        "duplicate_leaves": stats("repeated"),
        "exact_backups": stats("exact"),
        "neural_s": stats("inference_s"),
        "max_depth": stats("depth"),
    }


def results(out, settings, games, moves):
    csv_path = out / "games.csv"
    tmp = out / "games.tmp"
    with tmp.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(games)
    tmp.replace(csv_path)
    summary = v1_eval.summary(np.array(games)[:, :4])
    n = len(games)
    p = summary["wins"] / n
    z = 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    report = summary | {
        "win_rate": p,
        "wilson95": [max(0, center - delta), min(1, center + delta)],
        "settings": settings,
        "timing": timing(moves),
        "csv_sha256": v1.digest(csv_path),
        "complete": n == settings["games"],
    }
    v1.save(out / "report.json", report)
    return report


def evaluate(player, out, settings):
    dest = out / "settings.json"
    if dest.exists() and v1.read(dest) != settings:
        raise ValueError("cannot mix evaluation settings")
    if not dest.exists() and any(out.glob("deal-*.jsonl")):
        raise ValueError("missing settings for existing traces")
    v1.save(dest, settings)
    games, moves = [], []
    total = settings["games"]

    def progress(row):
        v1.save(
            out / "live.json",
            {
                "time": time.time(),
                "phase": "Playing",
                "finished": len(games),
                "games": total,
                "deal": row["deal"],
                "turn": row["turn"],
                "rank": row["rank"],
                "score": row["score"],
                "last": row["decision"],
            },
        )

    for deal in range(settings["seed"], settings["seed"] + total):
        game_row, decisions = play(
            player, deal, settings["budget"], out / f"deal-{deal}.jsonl", progress
        )
        games.append(game_row)
        moves.extend(decisions)
        report = results(out, settings, games, moves)
        status = {
            "time": time.time(),
            "phase": "Complete" if report["complete"] else "Playing",
            "games": total,
            "finished": len(games),
            "wins": report["wins"],
            "mean_score": report["mean_score"],
            "timing": report["timing"],
        }
        v1.save(out / "live.json", status)
        print(json.dumps(status), flush=True)
    return report


def reference(weights, tiered, samples, sims):
    """Time the original GPU tree on exactly one board, with a warm executable."""

    @jax.jit
    def search_one(w, s, key):
        batch = jax.tree.map(lambda x: x[None], s)
        result = root_trial.run(
            w, batch, key[None], sims, method="scaled", tiered_discount=tiered
        )
        return result.action[0], result.visits[0]

    cases = [(s, keys(np.uint32(deal), s.moves)[0]) for s, deal in samples]
    jax.block_until_ready(search_one(weights, *cases[0]))
    rows = []
    for s, key in cases:
        start = time.perf_counter()
        action, visits = jax.device_get(search_one(weights, s, key))
        elapsed = time.perf_counter() - start
        if int(visits.sum()) != sims:
            raise ValueError("incomplete reference search")
        rows.append(
            {"action": int(action), "visits": visits.tolist(), "seconds": elapsed}
        )
    return {
        "simulations": sims,
        "moves": rows,
        "median_s": float(np.median([r["seconds"] for r in rows])),
    }


def profile(weights, tiered, batches, out, budget):
    """Compare batch sizes on the same independent positions without scoring games."""
    # Use positions from a short greedy rollout, separate from all evaluation IDs.
    from . import rollout

    stream = rollout.start(np.uint32(1739000000), 1)
    samples = []
    for i in range(129):
        if i % 16 == 0:
            s = jax.tree.map(lambda x: x[0], jax.device_get(stream.states))
            legal, win, _ = profile_legal(s.board)
            if int(win) < 0 and int(legal.sum()) >= 2:
                samples.append((s, int(stream.ids[0])))
        if i < 128:
            stream, _ = rollout.chunk(
                stream, weights, 0, game.GAIN_DISCOUNT, False, 16, False
            )
    if not samples:
        raise ValueError("no profile positions")
    sims = budget.get("simulations", 256)
    if sims < 8 or sims % 2 or sims > 8192:
        raise ValueError("profile reference requires an even 8–8192 simulations")
    baseline = reference(weights, tiered, samples, sims)
    v1.save(out / "reference.json", baseline)
    print("JAX reference", sims, baseline["median_s"], flush=True)
    data = []
    for batch in batches:
        player = solo.Player.from_model(weights, batch, tiered)
        moves = [decide(player, s, np.uint32(key), budget) for s, key in samples]
        row = {
            "batch": batch,
            "timing": timing(moves),
            "moves": moves,
            "ranks": [int(s.board.max()) for s, _ in samples],
            "reference_matches": sum(
                a["action"] == b["action"]
                for a, b in zip(moves, baseline["moves"], strict=True)
            ),
        }
        if "simulations" in budget:
            row["median_speedup"] = (
                baseline["median_s"] / row["timing"]["search_s"]["p50"]
            )
        data.append(row)
        print(batch, row["timing"], flush=True)
        v1.save(out / "profile.json", data)


profile_legal = jax.jit(game.actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("generation", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--profile-batches", type=int, nargs="+")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seconds", type=float)
    group.add_argument("--simulations", type=int)
    args = parser.parse_args()
    if not 0 < args.games or args.seed < 0 or args.games + args.seed > 2**32:
        parser.error("invalid deal range")
    if jax.default_backend() != "gpu":
        parser.error("run on an isolated GPU worker")
    budget = (
        {"simulations": args.simulations}
        if args.simulations is not None
        else {"seconds": 1.0 if args.seconds is None else args.seconds}
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights, tiered = solo.load(args.root, args.generation)
        settings = {
            "generation": args.generation,
            "sha256": v1.digest(v1.folder(args.root, args.generation) / "model.npz"),
            "discount": game.discount_settings() if tiered else game.GAIN_DISCOUNT,
            "budget": budget,
            "batch": args.batch,
            "games": args.games,
            "seed": args.seed,
            "exploration_noise": False,
            "sample_moves": False,
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "source": {
                name: v1.digest(Path(__file__).with_name(name))
                for name in [
                    "solo.py",
                    "solo_tree.cpp",
                    "solo_eval.py",
                    "game.py",
                    "network.py",
                    "line_model.py",
                    "root_trial.py",
                    "search.py",
                ]
            },
        }
        if args.profile_batches:
            v1.save(
                out / "profile-settings.json",
                settings | {"batch": args.profile_batches},
            )
            profile(weights, tiered, args.profile_batches, out, budget)
        else:
            player = solo.Player.from_model(weights, args.batch, tiered)
            evaluate(player, out, settings)


if __name__ == "__main__":
    main()
