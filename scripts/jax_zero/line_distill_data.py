"""Frozen Gen 12 policy labels from teacher or student trajectories."""

import jax
import numpy as np

from . import efficiency, line_actor, line_label_trial, rollout, v1, v1_metrics
from . import line_benchmark as bench

TEACHER = "60372987c41907e4c49e1f4aeeb87c64bd017278df52287b48d056601e1d7c20"
GAMES = 2048
SIMS = 256
ROWS = 1 << 20
HELD = 1 << 17
SEARCH_BATCH = 8192
EVAL_SEED = 812800000
TRAIN_SEED = 834100000
FINAL_SEED = 851600000
FINAL_GAMES = 8192
ARMS = ("visits", "sharp", "hard", "pairwise", "student")
ROUNDS = 4
UPDATES = 3000


def train_seed(r):
    if not 1 <= r <= ROUNDS:
        raise ValueError("invalid collection round")
    return TRAIN_SEED + (r - 1) * GAMES


def verify_teacher(root):
    config = v1.read(root / "settings.json")
    path = v1.folder(root, 12) / "model.npz"
    if (
        config["architecture"] != "swipe-line-v8"
        or v1.digest(path) != TEACHER
        or v1.read(path.parent / "hashes.json")["model.npz"] != TEACHER
        or config["actor"] != line_actor.settings("baseline", 6, scalar=True, gain=True)
    ):
        raise ValueError("expected original V8 Gen 12 EMA and stock search")
    return config


def archived(folder):
    """The original search benchmark stays entirely outside training."""
    report = v1.read(folder / "report.json")
    cfg = report["settings"]
    if (
        cfg["sha256"] != TEACHER
        or cfg["seed"] != EVAL_SEED
        or cfg["games"] != GAMES
        or cfg["simulations"] != SIMS
        or cfg.get("root_method", "baseline") != "baseline"
        or cfg["exploration_noise"]
        or cfg["sample_moves"]
        or v1.digest(folder / "games.csv") != report["csv_sha256"]
    ):
        raise ValueError("unexpected held-out benchmark")
    games = np.loadtxt(folder / "games.csv", skiprows=1, delimiter=",", dtype=np.int64)
    np.testing.assert_array_equal(games[:, 0], EVAL_SEED + np.arange(GAMES))
    for tick in range(0, int(games[:, 1].max()), bench.CHUNK):
        with np.load(folder / "chunks" / f"{tick:06d}.npz") as a:
            lanes = a["lanes"]
            live = lanes >= 0
            ids = a["ids"][:, live]
            done = a["done"][:, live]
            turns = tick + np.arange(bench.CHUNK)[:, None]
            expected = games[lanes[live], 1][None, :]
            if (ids != games[lanes[live], 0]).any() or not np.array_equal(
                done.any(0), (expected <= tick + bench.CHUNK)[0]
            ):
                raise ValueError("inconsistent benchmark lane")
            keep = turns < expected
            if not np.array_equal(done[keep], (turns + 1 == expected)[keep]):
                raise ValueError("inconsistent terminal transition")
            yield (
                a["rows"][:, live][keep],
                ids[keep],
                np.broadcast_to(turns, ids.shape)[keep],
            )


def live_games(weights, seed, games, simulations, progress):
    """Original deals only. A refilled lane never contributes another position."""
    stream = rollout.start(np.uint32(seed), games)
    finished = np.zeros(games, bool)
    for tick in range(0, 20000, 8):
        stream, events = rollout.chunk(
            stream, weights, simulations, 0.995, False, 8, True
        )
        ids, rows, done = jax.device_get((events.ids, events.rows, events.done))
        keep = ids < seed + games
        ending = ids[done & keep].astype(np.int64) - seed
        if finished[ending].any() or len(np.unique(ending)) != len(ending):
            raise ValueError("repeated terminal deal")
        finished[ending] = True
        if tick % 128 == 0 or finished.all():
            progress(
                "Collecting",
                simulations=simulations,
                moves=tick + 8,
                finished=int(finished.sum()),
                games=games,
            )
        yield rows[keep], ids[keep], (tick + np.nonzero(keep)[0]).astype("i")
        if finished.all():
            return
    raise ValueError("unfinished deals")


def sample(chunks, count, rng, seed, games):
    """Sample once from all valid positions, including slow finishers."""
    rows, ids, turns = (np.concatenate(parts) for parts in zip(*chunks, strict=True))
    np.testing.assert_array_equal(np.sort(ids[turns == 0]), seed + np.arange(games))
    if ids.min() < seed or ids.max() >= seed + games:
        raise ValueError("unexpected training deals")
    if len(rows) < count:
        raise ValueError("too few unique positions")
    idx = rng.choice(len(rows), count, replace=False)
    return rows[idx], ids[idx].astype("u4"), turns[idx].astype("i")


def label_student(net, rows, ids, turns, progress):
    """Replay the teacher only at the public positions visited by the student."""
    for start in range(0, len(rows), SEARCH_BATCH):
        sl = slice(start, start + SEARCH_BATCH)
        states = efficiency.decode(rows[sl], turns[sl])
        rows[sl, 26:30] = np.asarray(
            line_label_trial.relabel(net, states, ids[sl], False)
        )
        if start % (SEARCH_BATCH * 8) == 0:
            progress(
                "Labelling student boards",
                positions=start + len(ids[sl]),
                total=len(ids),
            )


def check(rows):
    if rows.ndim != 2 or rows.shape[1] != 30 or not np.isfinite(rows).all():
        raise ValueError("invalid distillation observations")
    q = rows[:, 26:30]
    if (
        np.any(q < 0)
        or np.any(q[rows[:, 22:26] < 0])
        or np.any(q.sum(1) != 1)
        or np.any(q * SIMS != np.rint(q * SIMS))
    ):
        raise ValueError("invalid visit probabilities")


def choices(net, rows):
    # Resolve visit ties using the teacher's prior before symmetry augmentation.
    q = rows[:, 26:30]
    best = q == q.max(1, keepdims=True)
    move = q.argmax(1).astype("i")
    ix = np.flatnonzero(best.sum(1) > 1)
    for start in range(0, len(ix), GAMES):
        subset = ix[start : start + GAMES]
        padded = np.resize(subset, GAMES)
        p = np.asarray(v1_metrics.scalar_predict(net, rows[padded])[0])[: len(subset)]
        p = np.where(rows[subset, 22:26] == 0, np.maximum(p, 1e-6), 0)
        score = np.where(best[subset], p, -1.0)
        move[subset] = 3 - score[:, ::-1].argmax(1)
    return move


def targets(q, move, arm):
    if arm == "sharp":
        sq = q * q
        return sq / sq.sum(1, keepdims=True)
    if arm in ("hard", "pairwise"):
        return np.eye(4, dtype="f")[move]
    if arm in ("visits", "student"):
        return q
    raise ValueError(arm)


def panel(out, name, source, build, net):
    """Cache whole panels atomically, pinned to the exact source checkpoint."""
    meta = out / f"{name}.json"
    path = out / f"{name}.npz"
    if meta.exists():
        info = v1.read(meta)
        if info["source"] != source or info["sha256"] != v1.digest(path):
            raise ValueError(f"panel mismatch: {name}")
        with np.load(path) as a:
            rows, move = a["rows"], a["move"]
    else:
        rows, ids, turns = build()
        check(rows)
        move = choices(net, rows)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, rows=rows, move=move, ids=ids, turns=turns)
        tmp.replace(path)
        v1.save(meta, {"source": source, "sha256": v1.digest(path), "count": len(rows)})
    check(rows)
    return rows, move
