"""Measure overfitting and shared gradients on frozen swipe-line checkpoints."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import attention, distill_trial, learn, scale_trial, v1_metrics, v1_stream
from . import v1_eval as ev

STEPS = (24000, 48000, 96000)
# Last two arms share an initial model and include the same last three generations.
GROUPS = (
    ("score-weight", 41, 43, "visits", "quarter"),
    ("window", 42, 44, "short", "smallq"),
    ("window", 25, 44, "wide", "wideq"),
)
SAMPLES = 65536


def sample(root, seed):
    """Uniform positions without replacement within each original split."""
    edges = [0]
    held = {}
    selected = {}
    for g in range(25, 45):
        folder = root / f"gen-{g:04d}"
        distill_trial.verified(folder, ["episodes.npy", "replay.zst"])
        ep = np.load(folder / "episodes.npy", allow_pickle=False)
        edges.append(edges[-1] + int(ep[ep[:, 6] == 0, 1].sum()))
    rng = np.random.default_rng(seed)
    for _, first, last, key, _ in GROUPS:
        start = edges[first - 25]
        n = edges[last - 24] - start
        selected[key] = (
            start + rng.choice(n, SAMPLES, replace=False),
            np.empty((SAMPLES, 34), "f"),
        )
    for g in range(25, 45):
        with v1_stream.compressed(root / f"gen-{g:04d}" / "replay.zst", False) as f:
            train = v1_stream.get(f)
            held[g] = v1_stream.get(f)
        start, end = edges[g - 25 : g - 23]
        if len(train) != end - start:
            raise ValueError("wrong length")
        for idx, dest in selected.values():
            mask = (idx >= start) & (idx < end)
            dest[mask] = train[idx[mask] - start]
    for _, first, last, key, _ in GROUPS:
        rows = np.concatenate([held[i] for i in range(first, last + 1)])
        yield selected[key][1], v1_metrics.sample(rows, SAMPLES, seed + first)


def inner(a, b):
    """Only parameters shared by the policy, score and auxiliary heads."""
    return sum(
        jnp.vdot(x, y)
        for k in a
        if k not in {"policy", "value"}
        for x, y in zip(jax.tree.leaves(a[k]), jax.tree.leaves(b[k]), strict=True)
    )


@jax.jit
def gradients(weights, batch):
    def terms(w):
        p, g, f, a = learn.loss_terms(attention.mixed(w), batch)
        return (p + 0.25 * a).mean(), (g + 0.5 * f).mean()

    _, pull = jax.vjp(terms, weights)
    p = pull((1.0, 0.0))[0]
    s = pull((0.0, 1.0))[0]
    return jnp.stack((inner(p, p), inner(s, s), inner(p, s)))


def metrics(stats, weight):
    pp, ss, ps = np.asarray(stats, dtype=np.float64).T
    if not np.isfinite(stats).all() or np.any(pp <= 0) or np.any(ss <= 0):
        raise ValueError("undefined gradient angle")
    ratio = np.sqrt(ss.mean() / pp.mean())
    return {
        "rms_ratio": float(ratio),
        "weighted_ratio": float(ratio * weight),
        "cosine": float(np.mean(ps / np.sqrt(pp * ss))),
        "opposed": float(np.mean(ps < 0)),
    }


def measure(model, train, held, weight):
    tr = v1_metrics.losses(model, train)
    te = v1_metrics.losses(model, held)
    stats = [
        np.asarray(gradients(model, batch))
        for batch in train.reshape(-1, scale_trial.BATCH, 34)
    ]
    gap = {k: te[k] - tr[k] for k in tr}
    return {
        "train": tr,
        "held": te,
        "gap": gap,
        "score_gap": gap["gain"] + 0.5 * gap["final"],
        **metrics(stats, weight),
    }


def run(a):
    a.output.mkdir(parents=True)
    started = time.time()
    total = len(GROUPS) * len(STEPS) * 2
    info = {
        "settings": {
            "study": a.study,
            "seed": a.seed,
            "sample_positions": SAMPLES,
            "batch": scale_trial.BATCH,
            "groups": GROUPS,
            "steps": STEPS,
            "device": jax.devices()[0].device_kind,
        },
        "results": {},
    }
    rows = info["results"]

    def progress(phase):
        ev.save(
            a.output / "live.json",
            {
                "started": started,
                "time": time.time(),
                "phase": phase,
                "done": len(rows),
                "total": total,
                "unit": "checkpoints",
            },
        )

    progress("Sampling replay and held-out games")
    for group, (train, held) in zip(GROUPS, sample(a.root, a.seed), strict=True):
        folder, first, last, full, quarter = group
        source = a.output.parent / folder
        if json.loads((source / "live.json").read_text())["phase"] != "Completed":
            raise ValueError("missing paired source")
        for step in STEPS:
            for name, weight in ((full, 1.0), (quarter, 0.25)):
                tag = f"{name}-{step}"
                label = f"Gen {first}–{last} · {weight:g}×"
                progress(f"{label} · {step:,} updates")
                model = trial.load(source / f"{tag}.npz", "lines")
                row = measure(model, train, held, weight)
                row.update(label=label, step=step, score_weight=weight)
                rows[tag] = row
                ev.save(a.output / "screen.json", info)
                print(
                    tag,
                    row["score_gap"],
                    row["weighted_ratio"],
                    row["cosine"],
                    flush=True,
                )

    gap = ", ".join(
        f"{rows[full + '-96000']['score_gap']:.3f} → {rows[q + '-96000']['score_gap']:.3f}"
        for _, _, _, full, q in GROUPS
    )
    info["conclusion"] = (
        f"At 96k, switching from full to quarter weight changed the gap between held-out and training score losses by these amounts ({gap}). The first two pairs used three generations each, the third used 20."
    )
    info["note"] = (
        "Each pair uses the same 65,536 training positions and same-generation held-out positions. "
        "Ratio compares the RMS gradient norm of both weighted score losses with policy plus auxiliary losses in the shared layers. "
        "Cosine measures alignment. These are local gradients on averaged weights before clipping and Adam, so they cannot establish the cause of a training difference."
    )
    ev.save(a.output / "screen.json", info)
    progress("Completed")
