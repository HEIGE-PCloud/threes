"""Matched V8 policy fitting on archived teacher games, with no new search."""

import fcntl
import shutil
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import (
    line_actor,
    line_benchmark,
    line_boost_trial,
    root_report,
    v1,
    v1_eval,
)
from . import line_capacity as cap
from . import line_distill as distill
from . import line_distill_data as data
from . import scale_trial as scale

ROOT = Path("../swipe-line-v8/run")
SOURCE = Path("../swipe-distill-g12/results")
OUT = Path("results")
SEED = 882400000
GAMES = 8192
UPDATES = 6000
KEY = 139822
PROBES = (1000, 3000, UPDATES)


def progress(phase, **kw):
    status = dict(phase=phase, time=time.time(), **kw)
    v1.save(OUT / "live.json", status)
    print(status, flush=True)


def ready():
    if (OUT / "STOP").exists():
        progress("Paused")
        return False
    if (
        not (ROOT / "STOP").exists()
        or v1.read(ROOT / "live.json")["phase"] != "Stopped"
    ):
        raise RuntimeError("V8 must remain stopped")
    if shutil.disk_usage(OUT).free < 1024**3:
        raise RuntimeError("low disk space")
    return True


def load_panels():
    def panel(tag, seed, size):
        rows, _ = line_boost_trial.panel(SOURCE, tag, seed)
        if len(rows) != size:
            raise ValueError(tag)
        return rows

    held = panel("held", data.EVAL_SEED, data.HELD)
    rows = np.concatenate(
        [
            panel(f"teacher-{i}", data.train_seed(i), data.ROWS)
            for i in range(1, data.ROUNDS + 1)
        ]
    )

    # Exact first 64 minibatches from scale.block, before D4 augmentation.
    def draw(t):
        k, _ = jax.random.split(jax.random.fold_in(jax.random.key(KEY), t))
        return jax.random.randint(k, (scale.BATCH,), 0, len(rows))

    indices = jax.vmap(draw)(np.arange(1, 65, dtype="i"))
    train = rows[np.asarray(indices).ravel()]
    boards = rows[:, :16].astype("u1")
    other = np.pad(rows[:, 16:], ((0, 0), (0, 4)))
    return jax.device_put((boards, other)), train, held


def probe(w, panel, prior):
    p = distill.predict(line_actor.model(w, 6), panel)
    if np.any(p[panel[:, 22:26] < 0]) or not np.isfinite(p).all():
        raise ValueError("bad policy")
    return distill.policy_stats(panel[:, 26:30], prior, p)


def play(name, w, reference=None):
    net = line_actor.model(w, 6)
    games = []
    for i in range(0, GAMES, data.GAMES):
        progress("Zero-search games", arm=name, done=i, games=GAMES)
        games.append(v1_eval.play(net, 0, data.GAMES, lambda *_: None, seed=SEED + i))
    g = np.concatenate(games)
    np.testing.assert_array_equal(g[:, 0], SEED + np.arange(GAMES))
    if (g[:, 1] <= 0).any():
        raise ValueError("unfinished game")
    path = OUT / f"{name}.npy"
    np.save(path, g)
    result = v1_eval.summary(g) | {"sha256": v1.digest(path)}
    for ref in reference or ():
        base = np.load(OUT / f"{ref}.npy")
        np.testing.assert_array_equal(g[:, 0], base[:, 0])
        result["vs_" + ref] = root_report.paired(
            distill.metrics(g), distill.metrics(base)
        )
    return result


def study():
    if jax.default_backend() != "gpu":
        raise RuntimeError("expected CUDA")
    if not ready():
        return
    cfg = data.verify_teacher(ROOT)
    teacher = line_benchmark.load_actor(ROOT, 12, cfg)
    if v1.read(SOURCE / "live.json")["phase"] != "Complete":
        raise RuntimeError("missing source")
    spec = {
        "revision": Path("study.revision").read_text().strip(),
        "teacher": data.TEACHER,
        "arms": {k: [a, b, c, list(p)] for k, (a, b, c, p) in cap.ARMS.items()},
        "panels": {
            k: v1.read(SOURCE / f"{k}.json")["sha256"]
            for k in ["held"] + [f"teacher-{i}" for i in range(1, 5)]
        },
        "init_seed": cap.SEED,
        "fit_seed": KEY,
        "seed": SEED,
        "games": GAMES,
        "simulations": 0,
        "teacher_simulations": data.SIMS,
        "updates": UPDATES,
        "batch": scale.BATCH,
        "lr_scale": distill.LR_SCALE,
        "ema": scale.EMA,
        "precision": "bf16",
        "train": data.ROWS * data.ROUNDS,
        "held": data.HELD,
        "jax": jax.__version__,
    }
    path = OUT / "report.json"
    report = (
        v1.read(path)
        if path.exists()
        else {"settings": spec, "results": {}, "curves": {}}
    )
    if report["settings"] != spec:
        raise ValueError("settings changed")
    v1.save(path, report)
    progress("Checking archived panels")
    inputs, train, held = load_panels()
    net = line_actor.model(teacher, 6)
    train_prior = distill.predict(net, train)
    prior = distill.predict(net, held)
    results = report["results"]
    if "original" not in results:
        results["original"] = {
            "train": distill.policy_stats(train[:, 26:30], train_prior, train_prior),
            "held": distill.policy_stats(held[:, 26:30], prior, prior),
            "games": play("original", teacher),
        }
        v1.save(path, report)
    if results["original"]["games"]["sha256"] != v1.digest(OUT / "original.npy"):
        raise ValueError("bad baseline")
    for name in cap.ARMS:
        if not ready():
            return
        model = OUT / f"{name}-ema.npz"
        if name in results:
            row = results[name]
            if row["games"]["sha256"] != v1.digest(OUT / f"{name}.npy") or row[
                "model"
            ] != v1.digest(model):
                raise ValueError("bad completed artifact")
            continue
        begin = time.monotonic()
        w = cap.expand(teacher, name)
        n = sum(x.size for x in jax.tree.leaves(w))
        progress("Checking initial policy", arm=name, parameters=n)
        p = distill.predict(line_actor.model(w, 6), held)
        err = float(np.abs(p - prior).mean())
        mismatch = int(
            np.count_nonzero(p[:, ::-1].argmax(1) != prior[:, ::-1].argmax(1))
        )
        if not np.isfinite(err) or err > 0.001 or mismatch > len(p) * 0.01:
            raise ValueError(f"initial policy drift {err} / {mismatch}")
        state = scale.initial(w)
        curve = report["curves"][name] = []
        for step in range(scale.INTERVAL, UPDATES + 1, scale.INTERVAL):
            if not ready():
                return
            progress(
                "Fitting policy", arm=name, updates=step - scale.INTERVAL, total=UPDATES
            )
            state, stats = scale.block(
                state,
                *inputs,
                jax.random.key(KEY),
                bf16=True,
                online=True,
                initial_age=0,
                lr_scale=distill.LR_SCALE,
                outcome="policy",
            )
            stats = np.asarray(stats)
            if int(state[-1]) != step or not np.isfinite(stats).all():
                raise FloatingPointError(f"{name} at {step}")
            point = {
                "step": step,
                "loss": float(stats[:, 0].mean()),
                "grad": float(stats[:, 1].mean()),
            }
            if step in PROBES:
                point["train"] = probe(state[3], train, train_prior)
                point["held"] = probe(state[3], held, prior)
            point["seconds"] = time.monotonic() - begin
            curve.append(point)
            v1.save(path, report)
        trial.save(model, state[3])
        trial.save(OUT / f"{name}-state.npz", state)
        refs = ["original"] if name == "base" else ["original", "base"]
        games = play(name, state[3], refs)
        results[name] = {
            "parameters": n,
            "initial_mean_abs": err,
            "initial_changed": mismatch,
            "model": v1.digest(model),
            "games": games,
            "seconds": time.monotonic() - begin,
        }
        v1.save(path, report)
        print(name, games["mean_score"], games["wins"], flush=True)
        del state, w
    progress("Complete", arms=list(cap.ARMS))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study()
