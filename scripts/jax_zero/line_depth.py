"""Fresh, fixed-budget Swipe-Line policy students at four network depths."""

import fcntl
import time
from pathlib import Path
from statistics import NormalDist

import jax
import numpy as np

from . import architecture_trial as trial
from . import line_distill as distill
from . import line_distill_data as data
from . import line_model, line_noise, line_teachers, v1, v1_metrics
from . import line_transfer as transfer
from . import line_transfer_report as analysis
from . import scale_trial as scale
from .line_capacity_trial import OUT, ROOT, progress

PARENT = Path("../swipe-transfer-g12/results")
REPORT = OUT / "report.json"
LIMIT = 1004994
# Blocks -> hidden widths in the ordered-line MLP and the per-cell MLP.
WIDTHS = {6: (352, 192), 9: (232, 136), 12: (176, 88), 18: (112, 80)}
SEEDS = transfer.SEEDS
DEAL = 946500000
CHECKS = (12000, 24000)
END = CHECKS[-1]


def initialize(depth, seed):
    line, cell = WIDTHS[depth]
    w = line_model.initialize(
        seed,
        depth=depth,
        width=48,
        line_hidden=line,
        cell_hidden=cell,
        scalar_score=True,
        discounted_gain=True,
        policy_hidden=64,
    )
    # Use identical non-block tensors for a given seed. The random stream in
    # line_model otherwise generates different heads after different trunks.
    if depth != 6:
        w = {**initialize(6, seed), "blocks": w["blocks"]}
    else:
        w["gain"] = jax.tree.map(jax.numpy.zeros_like, w["gain"])
    count(w)
    return w


def count(w):
    total = sum(x.size for x in jax.tree.leaves(w))
    if total > LIMIT or total < LIMIT * 0.99:
        raise ValueError(f"outside matched parameter budget: {total}")
    return total


def select(report, labels, folder=PARENT):
    """Select just once on the previous study's deals and plain base student."""
    cfg = report["settings"]
    if (
        not report["complete"]
        or cfg["labels"] != labels
        or cfg["simulations"] != 0
        or cfg["seeds"] != list(SEEDS)
        or cfg["games"] != transfer.GAMES
        or cfg["deal"] != transfer.DEAL
        or len(report["results"]) != 73
    ):
        raise ValueError("expected completed teacher comparison")
    means = {}
    for method in line_teachers.METHODS:
        scores = []
        for seed in SEEDS:
            name = analysis.tag("base", method, seed, transfer.BUDGET)
            path = folder / f"{name}.npy"
            row = report["results"][name]["games"]
            if v1.digest(path) != row["sha256"]:
                raise ValueError("base games changed")
            g = np.load(path, allow_pickle=False)
            np.testing.assert_array_equal(
                g[:, 0], np.arange(transfer.GAMES) + transfer.DEAL
            )
            if (g[:, 1] <= 0).any() or g[:, 2].mean() != row["mean_score"]:
                raise ValueError("invalid base games")
            scores.append(row["mean_score"])
        means[method] = float(np.mean(scores))
        np.testing.assert_allclose(
            means[method],
            report["summary"][str(transfer.BUDGET)]["base-" + method]["mean_score"],
        )
    return max(means, key=means.get), means


def key(depth, seed, step):
    return f"d{depth}-{seed}-{step}"


def summarize(report, folder=OUT):
    """Compare all three deeper models to six blocks, with paired deals."""
    info = {}
    for step in CHECKS:
        group = info[str(step)] = {}
        control = None
        for depth in WIDTHS:
            tags = [key(depth, seed, step) for seed in SEEDS]
            if any(k not in report["results"] for k in tags):
                continue
            panels = []
            for tag in tags:
                path = folder / f"{tag}.npy"
                if v1.digest(path) != report["results"][tag]["games"]["sha256"]:
                    raise ValueError(f"changed games: {tag}")
                g = np.load(path, allow_pickle=False)
                np.testing.assert_array_equal(g[:, 0], DEAL + np.arange(transfer.GAMES))
                if (g[:, 1] <= 0).any():
                    raise ValueError("unfinished games")
                panels.append(analysis.metrics(g))
            x = np.stack(panels)
            entry = group[str(depth)] = {
                "score_per_seed": x[:, :, 0].mean(1).tolist(),
                "mean_score": float(x[:, :, 0].mean()),
                "early_percent": float(x[:, :, 1].mean()),
                "6144_percent": float(x[:, :, 2].mean()),
                "win_percent": float(x[:, :, 3].mean()),
                "held_kl": float(
                    np.mean([report["results"][k]["held"]["kl"] for k in tags])
                ),
                "median_inference_ms": float(
                    np.median([report["results"][k]["inference_ms"] for k in tags])
                ),
            }
            if depth == 6:
                control = x
            elif control is not None:
                entry["vs_6"] = analysis.compare(x, control)
                delta = (x[:, :, 0] - control[:, :, 0]).mean(0)
                z = NormalDist().inv_cdf(1 - 0.025 / (len(WIDTHS) - 1))
                half = z * delta.std(ddof=1) / np.sqrt(len(delta))
                entry["score_family_95"] = [
                    float(delta.mean() + s * half) for s in (-1, 1)
                ]
    return info


def inference_ms(net, rows):
    """Synchronized forward-only time at the search batch size, after warmup."""
    x = jax.device_put(rows[: data.SEARCH_BATCH, :26])
    jax.block_until_ready(v1_metrics.scalar_predict(net, x))
    times = []
    for _ in range(15):
        start = time.perf_counter()
        jax.block_until_ready(v1_metrics.scalar_predict(net, x))
        times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def fit(report, depth, seed, inputs, held, train):
    run = f"d{depth}-{seed}"
    results = report["results"]
    if key(depth, seed, END) in results:
        return
    state = scale.initial(initialize(depth, seed))
    curve = report["curves"].setdefault(run, [])
    mid = key(depth, seed, CHECKS[0])
    if mid in results:
        path = OUT / f"{mid}-state.npz"
        if results[mid]["state"] != v1.digest(path):
            raise ValueError("corrupt optimizer checkpoint")
        state = trial.restore(path, state)
        if int(state[-1]) != CHECKS[0]:
            raise ValueError("unexpected Adam age")
    curve[:] = [point for point in curve if point["step"] <= int(state[-1])]
    for step in range(int(state[-1]) + scale.INTERVAL, END + 1, scale.INTERVAL):
        line_noise.guard()
        progress(
            "Training",
            run=run,
            done=step - scale.INTERVAL,
            total=END,
            completed_fits=sum(k.endswith(f"-{END}") for k in results),
        )
        begin = time.monotonic()
        state, stats = scale.block(
            state, *inputs, jax.random.key(seed), bf16=True, outcome="policy"
        )
        stats = np.asarray(stats)
        if not np.isfinite(stats).all() or int(state[-1]) != step:
            raise FloatingPointError(run)
        point = {
            "step": step,
            "seconds": time.monotonic() - begin,
            "loss": float(stats[:, 0].mean()),
            "grad": float(stats[:, 1].mean()),
            "lr": float(stats[-1, 2]),
        }
        curve.append(point)
        if step in CHECKS or step == 6000:
            net = line_model.mixed(state[3])
            point["held"] = v1_metrics.compare(
                distill.predict(net, held), held[:, 26:30]
            )
            point["train"] = v1_metrics.compare(
                distill.predict(net, train), train[:, 26:30]
            )
        v1.save(REPORT, report)
        if step not in CHECKS:
            continue
        name = key(depth, seed, step)
        row = {
            "held": point["held"],
            "train": point["train"],
            "inference_ms": inference_ms(net, held),
            "parameters": count(state[3]),
        }
        model = OUT / f"{name}.npz"
        trial.save(model, state[3])
        row["model"] = v1.digest(model)
        if step != END:
            optimizer = OUT / f"{name}-state.npz"
            trial.save(optimizer, state)
            row["state"] = v1.digest(optimizer)
        row["games"] = transfer.evaluate(name, net, deal=DEAL)
        results[name] = row
        report["summary"] = summarize(report)
        v1.save(REPORT, report)
        print(
            "Completed",
            name,
            row["games"]["mean_score"],
            row["games"]["wins"],
            flush=True,
        )


def main():
    line_noise.guard()
    if jax.default_backend() != "gpu":
        raise RuntimeError("expected GPU")
    data.verify_teacher(ROOT)
    manifest = transfer.checked_labels()
    parent = PARENT / "report.json"
    method, means = select(v1.read(parent), manifest)
    counts = {str(d): count(initialize(d, SEEDS[0])) for d in WIDTHS}
    settings = {
        "revision": Path("study.revision").read_text().strip(),
        "parent": v1.digest(parent),
        "teacher": method,
        "selection_scores": means,
        "label_manifest": v1.digest(transfer.LABELS / "labels.json"),
        "widths": {str(d): list(v) for d, v in WIDTHS.items()},
        "parameters": counts,
        "limit": LIMIT,
        "seeds": list(SEEDS),
        "deal": DEAL,
        "games": transfer.GAMES,
        "updates": list(CHECKS),
        "batch": scale.BATCH,
        "simulations": 0,
        "train": data.ROUNDS * data.ROWS,
        "held": data.HELD,
        "ema": scale.EMA,
        "precision": "bf16",
        "init": "fresh",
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
            "summary": {},
            "complete": False,
        }
    )
    if report["settings"] != settings:
        raise ValueError("settings changed on restart")
    for tag, row in report["results"].items():
        if (
            v1.digest(OUT / f"{tag}.npz") != row["model"]
            or v1.digest(OUT / f"{tag}.npy") != row["games"]["sha256"]
        ):
            raise ValueError(f"corrupt fitted model or games: {tag}")
    v1.save(REPORT, report)
    progress("Preparing panels", teacher=method, parameters=counts)
    held, q = transfer.panel("held", manifest)
    held[:, 26:30] = q[method]
    inputs, x, targets = transfer.dataset(manifest)
    train = {}
    for seed in SEEDS:
        ix = transfer.train_probe(seed, len(x))
        train[seed] = np.concatenate([x[ix], targets[method][ix]], axis=1)
    selected = inputs[method]
    del inputs, x, targets
    for depth in WIDTHS:
        for seed in SEEDS:
            fit(report, depth, seed, selected, held, train[seed])
        jax.clear_caches()
    report["summary"] = summarize(report)
    if any(len(group) != len(WIDTHS) for group in report["summary"].values()):
        raise ValueError("incomplete comparison")
    report["complete"] = True
    v1.save(REPORT, report)
    progress("Complete", fits=len(WIDTHS) * len(SEEDS))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
