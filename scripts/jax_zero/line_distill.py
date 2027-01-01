"""Compare five policy-only students of the original V8 Gen 12 search."""

import argparse
import fcntl
import shutil
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import line_actor, line_benchmark, root_report, v1, v1_eval, v1_metrics
from . import line_distill_data as data
from . import scale_trial as scale

FIT_SEED = 418397
LR_SCALE = 4.0


def settings(revision):
    return {
        "revision": revision,
        "teacher": data.TEACHER,
        "simulations": data.SIMS,
        "exploration": False,
        "arms": list(data.ARMS),
        "train_seeds": [data.train_seed(i) for i in range(1, data.ROUNDS + 1)],
        "games_per_round": data.GAMES,
        "positions_per_round": data.ROWS,
        "updates_per_round": data.UPDATES,
        "held": data.HELD,
        "eval_seed": data.EVAL_SEED,
        "final_seed": data.FINAL_SEED,
        "final_games": data.FINAL_GAMES,
        "fit_seed": FIT_SEED,
        "precision": "bf16",
        "batch": scale.BATCH,
        "ema": scale.EMA,
        "lr_scale": LR_SCALE,
        "jax": jax.__version__,
    }


def policy_stats(q, prior, p):
    # Raw play breaks ties in favor of the last action. Ambiguous search
    # winners affect KL only, never the counts of adopted or lost moves.
    eligible = (q == q.max(1, keepdims=True)).sum(1) == 1
    target = q.argmax(1)
    before = (3 - prior[:, ::-1].argmax(1)) == target
    after = (3 - p[:, ::-1].argmax(1)) == target
    if not np.isfinite(p).all() or not eligible.any():
        raise ValueError("invalid policy panel")
    return {
        "kl": v1_metrics.compare(p, q)["kl"],
        "unique": int(eligible.sum()),
        "agreement": float(after[eligible].mean()),
        "initial_mismatches": int((eligible & ~before).sum()),
        "adopted": int((eligible & ~before & after).sum()),
        "lost": int((eligible & before & ~after).sum()),
    }


def predict(net, rows):
    return np.concatenate(
        [
            np.asarray(v1_metrics.scalar_predict(net, rows[i : i + data.GAMES])[0])
            for i in range(0, len(rows), data.GAMES)
        ]
    )


def metrics(games):
    _, moves, scores, rank = games.T
    return np.stack(
        (scores, 100 * (moves < 200), 100 * (rank >= 14), 100 * (rank == 15)), axis=1
    )


def evaluate(out, tag, panel, weights, start, final):
    rows, prior = panel
    net = line_actor.model(weights, 6)
    result = policy_stats(rows[:, 26:30], prior, predict(net, rows))
    for name, seed, count in (
        ("validation", data.EVAL_SEED, data.GAMES),
        ("fresh", data.FINAL_SEED, data.FINAL_GAMES),
    ):
        if name == "fresh" and not final:
            continue
        games = v1_eval.play(net, 0, count, lambda *_: None, seed=seed)
        np.testing.assert_array_equal(games[:, 0], seed + np.arange(count))
        path = out / f"{tag}-{name}.npy"
        np.save(path, games)
        entry = v1_eval.summary(games)
        entry["sha256"] = v1.digest(path)
        if tag != "start":
            refs = ["start"]
            if not tag.startswith("visits-"):
                refs.append("visits-" + tag.split("-")[-1])
            for other in refs:
                ref = out / f"{other}-{name}.npy"
                if v1.digest(ref) != start[other][name]["sha256"]:
                    raise ValueError("bad evaluation reference")
                baseline = np.load(ref)
                np.testing.assert_array_equal(games[:, 0], baseline[:, 0])
                entry[f"paired_vs_{other}"] = root_report.paired(
                    metrics(games), metrics(baseline)
                )
        result[name] = entry
    return result


def fit(state, pools, arm, progress):
    count = sum(len(rows) for rows, _ in pools)
    # Keep the shape constant so all rounds share one compiled update per loss.
    boards = np.zeros((data.ROUNDS * data.ROWS, 16), dtype="u1")
    other = np.zeros((len(boards), 18), "f")
    offset = 0
    for rows, move in pools:
        sl = slice(offset, offset + len(rows))
        boards[sl] = rows[:, :16]
        other[sl, :10] = rows[:, 16:26]
        other[sl, 10:14] = data.targets(rows[:, 26:30], move, arm)
        offset += len(rows)
    boards, other = jax.device_put((boards, other))
    objective = "pairwise" if arm == "pairwise" else "policy"
    age = int(state[-1])
    if count > len(boards) or data.UPDATES % scale.INTERVAL:
        raise ValueError("bad fit schedule")
    for update in range(0, data.UPDATES, scale.INTERVAL):
        progress("Training", arm=arm, updates=age + update, eligible=count)
        state, stats = scale.block(
            state,
            boards,
            other,
            jax.random.key(FIT_SEED),
            bf16=True,
            online=True,
            valid_rows=count,
            lr_scale=LR_SCALE,
            initial_age=0,
            outcome=objective,
        )
        stats = np.asarray(stats)
        if (
            int(state[-1]) != age + update + scale.INTERVAL
            or not np.isfinite(stats).all()
        ):
            raise FloatingPointError(arm)
    return state, float(stats[:, 0].mean())


def experiment(root, control, out, revision, config):
    dest = out / "report.json"
    spec = settings(revision)
    report = v1.read(dest) if dest.exists() else {"settings": spec, "results": {}}
    if report["settings"] != spec:
        raise ValueError("resume settings changed")
    results = report["results"]
    v1.save(dest, report)
    current = 0

    def progress(phase, **kw):
        status = {"phase": phase, "time": time.time(), "round": current, **kw}
        print(status, flush=True)
        v1.save(out / "live.json", status)

    def guard():
        if (out / "STOP").exists():
            progress("Paused")
            return False
        if (
            not (root / "STOP").exists()
            or v1.read(root / "live.json")["phase"] != "Stopped"
        ):
            raise RuntimeError("V8 is no longer paused")
        if shutil.disk_usage(out).free < 2 * 1024**3:
            raise RuntimeError("low disk space")
        return True

    if not guard():
        return
    base = line_benchmark.load_actor(root, 12, config)
    net = line_actor.model(base, 6)
    progress("Loading held-out search trajectories")
    held, _ = data.panel(
        out,
        "held",
        data.TEACHER,
        lambda: data.sample(
            data.archived(control),
            data.HELD,
            np.random.default_rng(FIT_SEED),
            data.EVAL_SEED,
            data.GAMES,
        ),
        net,
    )
    panel = (held, predict(net, held))
    if "start" not in results:
        progress("Measuring initial student")
        results["start"] = evaluate(out, "start", panel, base, results, True)
        v1.save(dest, report)

    # The teacher actor is immutable. Each arm gets separate Adam and EMA states.
    states = {name: scale.initial(base) for name in data.ARMS}
    teacher_pool = []
    student_pool = []
    for current in range(1, data.ROUNDS + 1):
        if not guard():
            return
        seed = data.train_seed(current)
        total = current * data.UPDATES

        def collect(learner, seed=seed, current=current):
            actor = net if learner is None else line_actor.model(learner, 6)
            simulations = data.SIMS if learner is None else 0
            rows, ids, turns = data.sample(
                data.live_games(actor, seed, data.GAMES, simulations, progress),
                data.ROWS,
                np.random.default_rng(FIT_SEED + current),
                seed,
                data.GAMES,
            )
            if learner is not None:
                data.label_student(net, rows, ids, turns, progress)
            return rows, ids, turns

        progress("Preparing common teacher data")
        teacher_pool.append(
            data.panel(
                out, f"teacher-{current}", data.TEACHER, lambda: collect(None), net
            )
        )
        for name in data.ARMS:
            if not guard():
                return
            tag = f"{name}-{total}"
            path = out / f"{tag}.npz"
            state = states[name]
            if name == "student":
                progress("Preparing learner trajectories", arm=name)
                source = (
                    data.TEACHER
                    if current == 1
                    else results[f"student-{total - data.UPDATES}"]["sha256"]
                )
                student_pool.append(
                    data.panel(
                        out,
                        f"student-{current}-boards",
                        source,
                        lambda state=state: collect(state[3]),
                        net,
                    )
                )
            if tag in results:
                if v1.digest(path) != results[tag]["sha256"]:
                    raise ValueError(f"corrupt state {tag}")
                states[name] = trial.restore(path, state)
                if int(states[name][-1]) != total:
                    raise ValueError("wrong optimizer age")
                continue
            begin = time.monotonic()
            state, loss = fit(
                state,
                student_pool if name == "student" else teacher_pool,
                name,
                progress,
            )
            if int(state[-1]) != total:
                raise ValueError("incorrect number of updates")
            trial.save(path, state)
            progress("Measuring zero-search gameplay", arm=name, updates=total)
            row = evaluate(out, tag, panel, state[3], results, current == data.ROUNDS)
            row.update(
                last_loss=loss, sha256=v1.digest(path), seconds=time.monotonic() - begin
            )
            results[tag] = row
            states[name] = state
            if current == data.ROUNDS:
                trial.save(out / f"{name}-ema.npz", state[3])
                row["ema_sha256"] = v1.digest(out / f"{name}-ema.npz")
            v1.save(dest, report)
            print(tag, row["agreement"], row["validation"]["mean_score"], flush=True)
    progress("Complete", arms=list(data.ARMS), updates=data.ROUNDS * data.UPDATES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "control", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if jax.default_backend() != "gpu":
            raise RuntimeError("expected a GPU")
        experiment(
            args.root,
            args.control,
            args.out,
            args.revision,
            data.verify_teacher(args.root),
        )
