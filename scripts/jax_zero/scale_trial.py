"""Compare two CNN sizes and attention models from scratch on frozen replay."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from . import architecture_eval, attention, budget, learn, network
from . import architecture_trial as trial

MODELS = ("cnn-134k", "cnn-268k", "hybrid-268k", "transformer-268k")
BATCH = 2048
STEPS = 24000
EXTENDED = 96000
WARMUP = 2000
PEAK = 4e-4
EMA = 0.999
INTERVAL = 1000
SAMPLES = 131072


def rate(step):
    progress = jnp.maximum(step - WARMUP, 0) / (STEPS - WARMUP)
    original = (
        PEAK
        * jnp.minimum(step / WARMUP, 1.0)
        * (0.6 + 0.4 * jnp.cos(jnp.pi * progress))
    )

    # Continue smoothly from the 24k floor without a second warmup.
    phase = jnp.clip((step - STEPS) / (EXTENDED - STEPS), 0.0, 1.0)
    tail = PEAK * 0.2 * (0.6 + 0.4 * jnp.cos(jnp.pi * phase))
    return jnp.where(step <= STEPS, original, tail)


def initial(weights):
    zeros = jax.tree.map(jnp.zeros_like, weights)
    return weights, zeros, zeros, weights, jnp.int32(0)


def online_rate(age, initial_age=432000):
    return 1.6e-5 / jnp.sqrt(1 + jnp.maximum(0, age - initial_age) / 4800000.0)


def weighted_loss(w, rows, score_weight, *, aux_count=8, mask=None):
    """Change the training objective only. Keep standard evaluation targets."""
    if network.scalar_score(w):
        policy, mse = learn.scalar_terms(w, rows)
        losses = policy + score_weight * mse
    else:
        policy, gain, final, aux = learn.loss_terms(w, rows, aux_count=aux_count)
        losses = policy + score_weight * gain + 0.5 * score_weight * final + 0.25 * aux
    if mask is None:
        return losses.mean()
    return jnp.where(mask, losses, 0.0).sum() / mask.sum()


@partial(
    jax.jit,
    static_argnames=("batch", "steps", "bf16", "online", "outcome", "aux_count"),
)
def block(
    state,
    boards,
    other,
    key,
    batch=BATCH,
    steps=INTERVAL,
    *,
    bf16=False,
    online=False,
    valid_rows=None,
    score_weight=None,
    row_start=None,
    lr_scale=None,
    initial_age=432000,
    outcome=None,
    aux_count=8,
    indices=None,
):
    if aux_count != 8 and score_weight is None:
        raise ValueError("auxiliary ablation requires a score model")
    perms = jnp.asarray(learn.permutations())

    if indices is not None and (
        indices.shape != (steps, batch)
        or score_weight is None
        or outcome is not None
        or row_start is not None
        or valid_rows is not None
    ):
        raise ValueError("invalid shuffled block")

    def objective(w, rows, mask):
        net = attention.mixed(w) if bf16 else w
        if outcome is not None:
            if score_weight is not None:
                raise ValueError("outcome and score targets are mutually exclusive")
            return learn.outcome_loss(net, rows, outcome)
        if score_weight is None:
            return learn.loss(net, rows)
        return weighted_loss(net, rows, score_weight, aux_count=aux_count, mask=mask)

    def update(carry, order):
        weights, m, v, ema, age = carry
        t = age + 1
        draw, aug = random.split(random.fold_in(key, t))
        if order is None:
            mask = None
            idx = random.randint(
                draw, (batch,), 0, len(boards) if valid_rows is None else valid_rows
            )
        else:
            mask = order >= 0
            idx = jnp.maximum(order, 0)
        if row_start is not None:
            # Select a contiguous replay window without repacking the GPU array.
            idx = idx + row_start
        rows = jnp.concatenate([boards[idx].astype(jnp.float32), other[idx]], axis=1)
        rows = rows[:, perms[random.randint(aug, (), 0, 8)]]
        cost, grad = jax.value_and_grad(objective)(weights, rows, mask)
        norm = jnp.sqrt(sum((g * g).sum() for g in jax.tree.leaves(grad)))
        grad = jax.tree.map(lambda g: g / jnp.maximum(norm, 1.0), grad)
        m = jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, m, grad)
        v = jax.tree.map(lambda a, g: 0.999 * a + 0.001 * g * g, v, grad)
        lr = online_rate(t, initial_age) if online else rate(t)
        if lr_scale is not None:
            lr = lr * lr_scale
        scale = lr * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        weights = jax.tree.map(
            lambda w, x, y: w - scale * x / (jnp.sqrt(y) + 1e-8), weights, m, v
        )
        # Shorten the averaging window during warmup to forget initial weights.
        alpha = jnp.maximum(1 - EMA, 1.0 / t)
        ema = jax.tree.map(lambda a, w: a + alpha * (w - a), ema, weights)
        return (weights, m, v, ema, t), jnp.stack([cost, norm, lr])

    if indices is None:
        return lax.scan(update, state, None, length=steps)

    # A final partially filled block must not advance Adam, EMA or the LR clock
    # for empty minibatches. Entirely padded rows always start with -1.
    def ordered(carry, order):
        return lax.cond(
            order[0] >= 0,
            update,
            lambda s, _: (s, jnp.zeros(3, dtype=jnp.float32)),
            carry,
            order,
        )

    return lax.scan(ordered, state, indices)


def data(source, last):
    cfg = json.loads((source / "settings.json").read_text())
    if cfg["discount"] != 0.995 or cfg["simulations"] != 256 or cfg["games"] != 2048:
        raise ValueError("unexpected replay")
    pools = budget.collections(source, last - 23, last, 2048)
    if any((p[:, 31] == 1).sum() != 2048 for p in pools):
        raise ValueError("missing games")
    rows = sum(map(len, pools[:-4]))
    boards, other = budget.pack(pools[:-4], rows)
    rng = np.random.default_rng(331)
    idx = rng.choice(rows, SAMPLES, replace=False)
    train = np.concatenate([boards[idx], other[idx]], axis=1)
    hold = np.concatenate(pools[-4:])
    valid = hold[rng.choice(len(hold), SAMPLES, replace=False)]
    probes = np.concatenate([valid, train]).reshape(-1, 1024, 34)
    return jax.device_put((boards, other, probes)), len(hold)


def fit(out, name, seed, inputs, *, state=None, until=STEPS, bf16=False):
    boards, other, probes = inputs
    if state is None:
        state = initial(trial.init(name, seed))
    start_step = int(state[-1])
    if (
        not 0 <= start_step < until <= 432000
        or start_step % INTERVAL
        or until % INTERVAL
    ):
        raise ValueError("invalid training range")
    with (out / f"{name}.jsonl").open("x") as log:
        for end in range(start_step + INTERVAL, until + 1, INTERVAL):
            start = time.perf_counter()
            state, stats = block(state, boards, other, random.key(seed + 1), bf16=bf16)
            stats = np.asarray(stats)
            elapsed = time.perf_counter() - start
            if not np.isfinite(stats).all() or int(state[-1]) != end:
                raise FloatingPointError(name)
            line = {
                "model": name,
                "step": end,
                "seconds": elapsed,
                "train_loss": float(stats[:, 0].mean()),
                "grad_norm": float(stats[:, 1].mean()),
                "lr": float(stats[-1, 2]),
            }
            for prefix, w in (("raw_", state[0]), ("", state[3])):
                x = np.asarray(budget.evaluate(w, probes)).reshape(2, SAMPLES, 5)
                if not np.isfinite(x).all():
                    raise FloatingPointError("probe")
                for tag, values in zip(
                    ("valid", "train"), x.mean(1, dtype=np.float64), strict=True
                ):
                    line.update(
                        {
                            prefix + tag + "_" + k: float(v)
                            for k, v in zip(trial.TERMS, values, strict=True)
                        }
                    )
            print(json.dumps(line), file=log, flush=True)
            print(
                seed,
                name,
                end,
                round(elapsed, 2),
                round(line["valid_total"], 6),
                flush=True,
            )
            if end in (12000, STEPS, until) or end % 24000 == 0:
                trial.save(out / f"{name}-{end}.npz", state[3])
                trial.save(out / f"{name}-state-{end}.npz", state)
    return state


def run(args):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    inputs, held = data(args.source, args.last)
    info = {
        "train": [args.last - 23, args.last - 4],
        "valid": [args.last - 3, args.last],
        "train_rows": len(inputs[0]),
        "heldout_rows": held,
        "probe_per_split": SAMPLES,
        "batch": BATCH,
        "updates": STEPS,
        "warmup": WARMUP,
        "lr": PEAK,
        "final_lr": PEAK * 0.2,
        "ema": EMA,
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "params": {
            k: sum(x.size for x in jax.tree.leaves(trial.init(k, 0)))
            for k in args.models
        },
    }
    print(info, flush=True)
    for i, seed in enumerate(args.seeds):
        out = args.output / f"run{seed}"
        out.mkdir(parents=True, exist_ok=False)
        (out / "trial.json").write_text(json.dumps(dict(info, seed=seed), indent=2))
        for name in args.models:
            fit(out, name, seed, inputs)
        tasks = ["policy", "search"] + (["speed"] if i == 0 else [])
        architecture_eval.evaluate(
            argparse.Namespace(
                source=args.source, run=out, models=args.models, tasks=tasks
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[401, 402, 403])
    run(parser.parse_args())
