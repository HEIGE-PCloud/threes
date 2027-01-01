"""Compare one small residual MLP and three LightGBM corrections on identical deals."""

import fcntl
import time
from pathlib import Path

import jax
import numpy as np

from . import (
    line_actor,
    line_benchmark,
    line_corrections,
    line_distill,
    root_report,
    v1,
    v1_eval,
)
from . import line_boost as boost
from . import line_distill_data as data

ROOT = Path("../swipe-line-v8/run")
SOURCE = Path("../swipe-distill-g12/results")
OUT = Path("results")
TRAIN = 1 << 18  # per panel
DEV = 1 << 13
SPLITS = (
    ("validation", data.EVAL_SEED, data.GAMES),
    ("fresh", data.FINAL_SEED, data.FINAL_GAMES),
)


def progress(phase, **kw):
    line_corrections.progress(OUT, phase, **kw)


def panel(source, tag, seed):
    info = v1.read(source / f"{tag}.json")
    path = source / f"{tag}.npz"
    if info["source"] != data.TEACHER or v1.digest(path) != info["sha256"]:
        raise ValueError(f"wrong source for {tag}")
    with np.load(path, allow_pickle=False) as f:
        rows, ids = f["rows"], f["ids"]
    data.check(rows)
    if ids.min() < seed or ids.max() >= seed + data.GAMES or len(rows) != info["count"]:
        raise ValueError(f"unexpected deals in {tag}")
    return rows, ids


def split(rows, ids, seed, train=TRAIN, dev=DEV):
    # Entire games are reserved for choosing the number of trees or MLP steps.
    rng = np.random.default_rng(boost.SEED + seed)
    valid = (ids - seed) < 128
    return tuple(
        rows[rng.choice(np.flatnonzero(mask), n, replace=False)]
        for mask, n in ((~valid, train), (valid, dev))
    )


def encode(net, rows):
    f = jax.jit(boost.features)
    hidden = np.empty((len(rows), 4, 160), "f")
    logits = np.empty((len(rows), 4), "f")
    for start in range(0, len(rows), 4096):
        sl = slice(start, start + 4096)
        hidden[sl], logits[sl] = jax.device_get(f(net, rows[sl, :26]))
    if not np.isfinite(hidden).all() or not np.isfinite(logits).all():
        raise ValueError("bad frozen prediction")
    return hidden, logits, rows[:, 26:30].copy()


def fit_tree(lgb, train, dev, log, *, rounds=boost.TREES, threads=16):
    # The raw margins tracked by LightGBM are corrections only. Softmax is
    # coupled within each board. No regression on a fixed residual label.
    x, base, q = train
    vx, vbase, vq = dev

    def matrix(a):
        return a.reshape(-1, a.shape[-1])

    ds = lgb.Dataset(matrix(x), label=q.ravel())
    valid = lgb.Dataset(matrix(vx), label=vq.ravel(), reference=ds)

    def obj(pred, dataset):
        return boost.derivatives(base, q, pred)

    def metric(pred, dataset):
        z = vbase + pred.reshape(vbase.shape)
        z -= z.max(1, keepdims=True)
        ce = np.log(np.exp(z).sum(1)) - (vq * z).sum(1)
        return "visit_ce", float(ce.mean()), False

    def report(env):
        if (env.iteration + 1) % 16 == 0 or env.iteration == 0:
            log(
                "Fitting trees",
                trees=env.iteration + 1,
                dev_ce=float(env.evaluation_result_list[0][2]),
            )

    return lgb.train(
        {
            "objective": obj,
            "metric": "None",
            "boost_from_average": False,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
            "num_threads": threads,
            "learning_rate": 0.15,
            "max_bin": 63,
            "num_leaves": boost.LEAVES,
            "max_depth": boost.DEPTH,
            "min_data_in_leaf": 128,
            "lambda_l2": 2.0,
            "seed": boost.SEED,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.5,
            "bagging_freq": 1,
        },
        ds,
        num_boost_round=rounds,
        valid_sets=[valid],
        feval=metric,
        callbacks=[report, lgb.early_stopping(32, verbose=False)],
    )


def fit_mlp(train, dev, log):
    train, dev = jax.device_put((train, dev))
    w = boost.mlp_init(train[0].shape[-1])
    zero = jax.tree.map(np.zeros_like, w)
    state = (w, zero, zero, np.int32(0))
    evaluate = jax.jit(boost.objective)
    best = None
    for i in range(250, 3001, 250):
        state, loss = boost.block(state, train)
        score = float(evaluate(state[0], *dev))
        if not np.isfinite(score) or not np.isfinite(np.asarray(loss)).all():
            raise FloatingPointError("MLP failed")
        log("Fitting MLP", updates=i, dev_ce=score)
        if best is None or score < best[0]:
            best = score, i, state[0]
    return best


def tree_inputs(arm, examples, rows):
    h, base, q = examples
    if arm == "hidden":
        return examples
    raw = np.asarray(jax.jit(boost.raw_features)(rows[:, :26]))
    return (raw if arm == "raw" else np.concatenate([h, raw], axis=2)), base, q


def fit(arm, train, dev, rows, valid):
    def log(phase, **kw):
        progress(phase, arm=arm, **kw)

    log("Preparing correction")
    if arm == "mlp":
        score, size, w = fit_mlp(train, dev, log)
        path = OUT / "mlp.npz"
        np.savez(path, *jax.device_get(w))
    else:
        import lightgbm

        dv = tree_inputs(arm, dev, valid)
        model = fit_tree(lightgbm, tree_inputs(arm, train, rows), dv, log)
        path = OUT / f"{arm}.txt"
        model.save_model(str(path))
        size = model.num_trees()
        score = model.best_score["valid_0"]["visit_ce"]
        w = boost.compile_forest(model)
        # Exact tree directions and thresholds, independent of the C++ predictor.
        x = dv[0]
        native = model.predict(
            x.reshape(-1, x.shape[-1]), raw_score=True, num_threads=12
        )
        pred = np.concatenate(
            [np.asarray(jax.jit(boost.forest)(w, a)).ravel() for a in np.split(x, 8)]
        )
        np.testing.assert_allclose(pred, native, atol=3e-5, rtol=1e-5)
        w = jax.device_put(w)
    log("Fitted", size=size, dev_ce=float(score))
    return w, {"size": size, "dev_ce": float(score), "sha256": v1.digest(path)}


def paired(games, ref):
    np.testing.assert_array_equal(games[:, 0], ref[:, 0])
    return root_report.paired(line_distill.metrics(games), line_distill.metrics(ref))


def eval_arm(net, arm, w, held, prior, report, source, details):
    progress("Testing held-out positions", arm=arm)
    infer = jax.jit(boost.corrected, static_argnames="arm")
    p = np.concatenate(
        [np.asarray(infer(net, w, b[:, :26], arm)) for b in np.split(held, 32)]
    )
    if np.any(p[held[:, 22:26] < 0]) or not np.isfinite(p).all():
        raise ValueError("invalid corrected policy")
    result = dict(details, **line_distill.policy_stats(held[:, 26:30], prior, p))
    for name, seed, count in SPLITS:
        path = SOURCE / f"start-{name}.npy"
        if v1.digest(path) != source["results"]["start"][name]["sha256"]:
            raise ValueError("bad starting games")
        ref = np.load(path)
        games = boost.play(net, w, arm, seed, count, progress)
        np.testing.assert_array_equal(games[:, 0], np.arange(count) + seed)
        if arm == "base":
            # Verify the exact deals, draw streams, action ties and terminal scores.
            np.testing.assert_array_equal(games, ref)
        dest = OUT / f"{arm}-{name}.npy"
        np.save(dest, games)
        stats = v1_eval.summary(games)
        stats["sha256"] = v1.digest(dest)
        stats["paired_vs_start"] = paired(games, ref)
        if arm not in ("base", "mlp"):
            path = OUT / f"mlp-{name}.npy"
            if v1.digest(path) != report["results"]["mlp"][name]["sha256"]:
                raise ValueError("bad MLP reference")
            stats["paired_vs_mlp"] = paired(games, np.load(path))
        result[name] = stats
        print(arm, name, stats["mean_score"], stats["wins"], flush=True)
    return result


def run():
    import lightgbm

    if jax.default_backend() != "gpu":
        raise RuntimeError("expected RTX GPU")
    config = data.verify_teacher(ROOT)
    net = line_actor.model(line_benchmark.load_actor(ROOT, 12, config), 6)
    source = v1.read(SOURCE / "report.json")
    if (
        source["settings"]["teacher"] != data.TEACHER
        or v1.read(SOURCE / "live.json")["phase"] != "Complete"
    ):
        raise ValueError("requires completed Gen 12 study")
    spec = {
        "revision": Path("study.revision").read_text().strip(),
        "teacher": data.TEACHER,
        "source": v1.digest(SOURCE / "report.json"),
        "objective": "stock-256-visit-ce",
        "seed": boost.SEED,
        "train": 4 * TRAIN,
        "dev": 4 * DEV,
        "held": data.HELD,
        "arms": list(boost.ARMS),
        "splits": list(map(list, SPLITS)),
        "lightgbm": lightgbm.__version__,
        "jax": jax.__version__,
    }
    dest = OUT / "report.json"
    report = v1.read(dest) if dest.exists() else {"settings": spec, "results": {}}
    if report["settings"] != spec:
        raise ValueError("changed run configuration")
    v1.save(dest, report)
    progress("Reading paired panels")
    held, _ = panel(SOURCE, "held", data.EVAL_SEED)
    prior = line_distill.predict(net, held)
    parts = []
    for i in range(1, 5):
        seed = data.train_seed(i)
        parts.append(split(*panel(SOURCE, f"teacher-{i}", seed), seed))
    rows, valid = (np.concatenate(v) for v in zip(*parts, strict=True))
    del parts
    progress("Extracting frozen features", positions=len(rows))
    train, dev = encode(net, rows), encode(net, valid)
    for arm in ("base", *boost.ARMS):
        if arm in report["results"]:
            for name, _, _ in SPLITS:
                if (
                    v1.digest(OUT / f"{arm}-{name}.npy")
                    != report["results"][arm][name]["sha256"]
                ):
                    raise ValueError("corrupt result")
            continue
        if (
            (OUT / "STOP").exists()
            or not (ROOT / "STOP").exists()
            or v1.read(ROOT / "live.json")["phase"] != "Stopped"
        ):
            progress("Paused")
            return
        begin = time.monotonic()
        w, meta = (None, {}) if arm == "base" else fit(arm, train, dev, rows, valid)
        result = eval_arm(net, arm, w, held, prior, report, source, meta)
        result["seconds"] = time.monotonic() - begin
        report["results"][arm] = result
        v1.save(dest, report)
    progress("Complete", arms=list(boost.ARMS))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
