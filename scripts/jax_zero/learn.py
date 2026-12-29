"""Discounted score learner matching scripts/zero.py. No MLX dependency."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, nn, random

from . import network

HEADER = b"THRSP01\n"


def permutations():
    board = np.arange(16).reshape(4, 4)
    directions = np.arange(4)
    result = []
    for _ in range(4):
        for b, d in ((board, directions), (board[:, ::-1], directions[[0, 1, 3, 2]])):
            idx = np.arange(34, dtype="i")
            idx[:16] = b.ravel()
            idx[22:26] = 22 + d
            idx[26:30] = 26 + d
            result.append(idx)
        board = np.rot90(board)
        directions = directions[[3, 2, 0, 1]]
    return np.stack(result)


def score_targets(points):
    atoms = jnp.asarray(network.SUPPORT)
    widths = jnp.diff(atoms)
    left = jnp.concatenate([widths[:1], widths])
    right = jnp.concatenate([widths, widths[-1:]])
    gap = jnp.clip(points, 0.0, atoms[-1])[:, None] - atoms
    return jnp.maximum(0.0, 1.0 - jnp.abs(gap) / jnp.where(gap < 0, left, right))


def loss(w, rows):
    logits, y = network.forward(w, rows)

    def ce(logits, target):
        return -(nn.log_softmax(logits) * target).sum(1)

    policy = ce(logits, rows[:, 26:30])
    gain = ce(y[:, 8:33], score_targets(rows[:, 33]))
    final = ce(y[:, 33:], score_targets(rows[:, 32]))
    ranks = rows[:, 30:31]
    survive = (rows[:, 31:32] > 50) | (ranks == 15)
    targets = jnp.concatenate([ranks >= jnp.arange(9, 16), survive], axis=1)
    aux = (nn.softplus(y[:, :8]) - targets * y[:, :8]).mean(1)
    return (policy + gain + 0.5 * final + 0.25 * aux).mean()


@partial(jax.jit, static_argnames=("batch", "steps"))
def train(weights, replay, key, lr, batch, steps):
    """Reset Adam per generation. Draw equal-sized strata from recent games."""
    zeros = jax.tree.map(jnp.zeros_like, weights)
    counts = [batch // len(replay)] * len(replay)
    counts[0] += batch - sum(counts)
    if min(counts) < 1:
        raise ValueError("training batch is smaller than the replay window")
    transforms = jnp.asarray(permutations())

    def update(carry, t):
        w, m, v = carry
        keys = random.split(random.fold_in(key, t), len(replay) + 1)
        rows = jnp.concatenate(
            [
                pool[random.randint(k, (n,), 0, len(pool))]
                for k, n, pool in zip(keys[:-1], counts, replay)
            ]
        )
        rows = rows[:, transforms[random.randint(keys[-1], (), 0, 8)]]
        cost, grad = jax.value_and_grad(loss)(w, rows)
        norm = jnp.sqrt(sum((g * g).sum() for g in grad))
        grad = jax.tree.map(lambda g: g / jnp.maximum(1.0, norm), grad)
        m = jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, m, grad)
        v = jax.tree.map(lambda a, g: 0.999 * a + 0.001 * g * g, v, grad)
        scale = lr * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t) * (1 - 0.8 * t / steps)
        w = jax.tree.map(lambda p, a, b: p - scale * a / (jnp.sqrt(b) + 1e-8), w, m, v)
        return (w, m, v), jnp.stack([cost, norm])

    (weights, _, _), stats = lax.scan(
        update, (weights, zeros, zeros), jnp.arange(1, steps + 1)
    )
    return weights, stats


def read(path):
    with path.open("rb") as f:
        if f.read(len(HEADER)) != HEADER:
            raise ValueError(f"wrong replay format in {path}")
    rows = np.memmap(path, dtype="<f4", mode="r", offset=len(HEADER)).reshape(-1, 34)
    if not len(rows) or rows[-1, 31] != 1:
        raise ValueError(f"truncated replay in {path}")
    return rows
