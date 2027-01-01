"""Three matched teachers x four policy architectures on frozen V8 positions."""

import fcntl
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import line_actor, line_benchmark, line_noise, root_report, v1, v1_eval
from . import line_distill as distill
from . import line_distill_data as data
from . import line_reasoning as models
from . import line_teachers as teachers
from . import line_transfer_report as analysis
from . import scale_trial as scale
from .line_capacity_trial import OUT, ROOT, progress

LABELS = Path("../swipe-teachers-g12/results")
LABEL_REV = "0a54fa776b5a435073c8231f96dae2fede7a327f"
REPORT = OUT / "report.json"
SEEDS = (139822, 707311, 412659)
DEAL = 926500000
GAMES = 8192
PROBES = (3000, 6000)
BUDGET = PROBES[-1]


def checked_labels():
    report = v1.read(LABELS / "labels.json")
    if not report["complete"] or report["settings"] != (
        teachers.spec() | {"revision": LABEL_REV}
    ):
        raise ValueError("incomplete or incompatible search labels")
    return report


def panel(tag, manifest):
    rows, _, _ = teachers.load(tag)
    targets = {"baseline": rows[:, 26:30].copy()}
    for method in teachers.METHODS[1:]:
        path = LABELS / f"{tag}-{method}.npy"
        if v1.digest(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"bad labels {path.name}")
        q = np.load(path, allow_pickle=False)
        teachers.validate(rows, q, q.argmax(1), method)
        targets[method] = q
    return rows, targets


def dataset(manifest):
    """Same order for every teacher. Keep the public features separate."""
    n = data.ROWS * data.ROUNDS
    x = np.empty((n, 26), "f")
    targets = {method: np.empty((n, 4), "f") for method in teachers.METHODS}
    for i in range(data.ROUNDS):
        sl = slice(i * data.ROWS, (i + 1) * data.ROWS)
        rows, q = panel(f"teacher-{i + 1}", manifest)
        x[sl] = rows[:, :26]
        for method, target in targets.items():
            target[sl] = q[method]
    boards = jax.device_put(x[:, :16].astype("u1"))
    other = np.zeros((n, 18), "f")
    other[:, :10] = x[:, 16:26]
    inputs = {}
    for method in teachers.METHODS:
        other[:, 10:14] = targets[method]
        inputs[method] = (boards, jax.device_put(other.copy()))
    return inputs, x, targets


def train_probe(seed, n):
    # Match the actual first 64 training batches before rotation/reflection.
    def draw(t):
        k, _ = jax.random.split(jax.random.fold_in(jax.random.key(seed), t))
        return jax.random.randint(k, (scale.BATCH,), 0, n)

    return np.asarray(jax.vmap(draw)(np.arange(1, 65, dtype="i"))).ravel()


def greedy(p):
    if not np.isfinite(p).all():
        raise FloatingPointError("policy")
    return 3 - p[:, ::-1].argmax(1)


def evaluate(name, net, *, deal=DEAL):
    line_noise.guard()
    begin = time.monotonic()

    def log(_, turn, done, total):
        if turn % 512 == 0 or done == total:
            progress(
                "Playing greedy games", run=name, turn=turn, done=done, total=total
            )

    progress("Playing greedy games", run=name, done=0, total=GAMES)
    games = v1_eval.play(net, 0, GAMES, log, seed=deal)
    np.testing.assert_array_equal(games[:, 0], deal + np.arange(GAMES))
    if (games[:, 1] <= 0).any():
        raise ValueError("unfinished deals")
    path = OUT / f"{name}.npy"
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, games)
    tmp.replace(path)
    return v1_eval.summary(games) | {
        "sha256": v1.digest(path),
        "seconds": time.monotonic() - begin,
    }


def update(state, inputs, key):
    state, stats = scale.block(
        state,
        *inputs,
        key,
        bf16=True,
        online=True,
        initial_age=0,
        lr_scale=distill.LR_SCALE,
        outcome="policy",
    )
    stats = np.asarray(stats)
    if not np.isfinite(stats).all():
        raise FloatingPointError("training")
    return state, {"loss": float(stats[:, 0].mean()), "grad": float(stats[:, 1].mean())}


def measure(w, student, method, held, held_targets, prior, train):
    net = line_actor.model(w, 6)
    probs = distill.predict(net, held)
    train_rows, train_target, train_prior = train
    result = {
        "held": {
            key: distill.policy_stats(q, prior, probs)
            for key, q in held_targets.items()
        },
        "train": distill.policy_stats(
            train_target, train_prior, distill.predict(net, train_rows)
        ),
    }
    if student != "base":
        # Retain all trained common blocks and bypass just the new computation.
        off = {k: v for k, v in w.items() if k != student}
        ablated = distill.predict(line_actor.model(off, 6), held)
        result["ablation"] = {
            "changed": int((greedy(probs) != greedy(ablated)).sum()),
            "disabled": distill.policy_stats(held_targets[method], prior, ablated),
        }
    return result


def save(report):
    report["summary"] = analysis.summarize(OUT, report)
    v1.save(REPORT, report)


def fit(report, base, student, method, seed, inputs, probes, train):
    run = f"{student}-{method}-{seed}"
    results = report["results"]
    if all(f"{run}-{step}" in results for step in PROBES):
        return
    line_noise.guard()
    w = models.initialize(base, student, seed)
    held, _, prior = probes
    initial = distill.predict(line_actor.model(w, 6), held)
    changed = int((greedy(initial) != greedy(prior)).sum())
    if changed or not np.allclose(initial, prior, atol=1e-6):
        raise ValueError(f"initial drift on {changed} boards")
    state = scale.initial(w)
    n = sum(x.size for x in jax.tree.leaves(w))
    if n > 1025570:
        raise ValueError("outside V8 parameter budget")
    curve = report["curves"][run] = []
    for step in range(scale.INTERVAL, BUDGET + 1, scale.INTERVAL):
        line_noise.guard()
        progress(
            "Training",
            run=run,
            parameters=n,
            done=step - scale.INTERVAL,
            total=BUDGET,
            completed_fits=sum(k.endswith(f"-{BUDGET}") for k in results),
        )
        begin = time.monotonic()
        state, stats = update(state, inputs, jax.random.key(seed))
        if int(state[-1]) != step:
            raise ValueError("wrong Adam age")
        stats.update(step=step, seconds=time.monotonic() - begin)
        curve.append(stats)
        v1.save(REPORT, report)
        if step not in PROBES:
            continue
        key = f"{run}-{step}"
        if key in results:
            # A short interrupted fit is replayed from its original seed.
            saved = trial.restore(OUT / f"{key}.npz", state[3])
            for a, b in zip(
                jax.tree.leaves(saved), jax.tree.leaves(state[3]), strict=True
            ):
                np.testing.assert_array_equal(a, b)
            continue
        model = OUT / f"{key}.npz"
        trial.save(model, state[3])
        row = measure(state[3], student, method, *probes, train)
        row.update(model=v1.digest(model), parameters=n, initial_changed=changed)
        row["games"] = evaluate(key, line_actor.model(state[3], 6))
        raw = analysis.metrics(np.load(OUT / f"{key}.npy"))
        for ref in (
            "original",
            analysis.tag("base", method, seed, step),
            analysis.tag(student, "baseline", seed, step),
        ):
            if ref in results:
                row["vs_" + ref] = root_report.paired(
                    raw, analysis.metrics(np.load(OUT / f"{ref}.npy"))
                )
        results[key] = row
        save(report)
        print(
            "Completed",
            key,
            row["games"]["mean_score"],
            row["games"]["wins"],
            flush=True,
        )


def main():
    line_noise.guard()
    if jax.default_backend() != "gpu":
        raise RuntimeError("expected GPU")
    cfg = data.verify_teacher(ROOT)
    base = line_benchmark.load_actor(ROOT, 12, cfg)
    net = line_actor.model(base, 6)
    manifest = checked_labels()
    settings = {
        "revision": Path("study.revision").read_text().strip(),
        "labels": manifest,
        "teachers": list(teachers.METHODS),
        "students": list(models.STUDENTS),
        "seeds": list(SEEDS),
        "deal": DEAL,
        "games": GAMES,
        "simulations": 0,
        "probes": list(PROBES),
        "batch": scale.BATCH,
        "lr_scale": distill.LR_SCALE,
        "ema": scale.EMA,
        "train": data.ROWS * data.ROUNDS,
        "held": data.HELD,
        "precision": "bf16",
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
    }
    report = (
        v1.read(REPORT)
        if REPORT.exists()
        else {
            "settings": settings,
            "results": {},
            "curves": {},
            "complete": False,
        }
    )
    if report["settings"] != settings:
        raise ValueError("changed experiment settings")
    for name, row in report["results"].items():
        if v1.digest(OUT / f"{name}.npy") != row["games"]["sha256"]:
            raise ValueError("corrupt games")
        if name != "original" and v1.digest(OUT / f"{name}.npz") != row["model"]:
            raise ValueError("corrupt checkpoint")
    progress("Checking all panels")
    held, held_targets = panel("held", manifest)
    prior = distill.predict(net, held)
    probes = held, held_targets, prior
    if "original" not in report["results"]:
        report["results"]["original"] = {
            "games": evaluate("original", net),
            "held": {
                k: distill.policy_stats(q, prior, prior)
                for k, q in held_targets.items()
            },
        }
        save(report)
    inputs, x, targets = dataset(manifest)
    samples = {}
    for seed in SEEDS:
        ix = train_probe(seed, len(x))
        samples[seed] = ix, distill.predict(net, x[ix])
    for student in models.STUDENTS:
        for seed in SEEDS:
            ix, train_prior = samples[seed]
            for method in teachers.METHODS:
                train = x[ix], targets[method][ix], train_prior
                fit(report, base, student, method, seed, inputs[method], probes, train)
    total = len(models.STUDENTS) * len(teachers.METHODS) * len(SEEDS)
    if len(report["results"]) != total * len(PROBES) + 1:
        raise ValueError("incomplete results")
    report["complete"] = True
    save(report)
    progress("Complete", fits=total)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
