"""Discounted score learner matching scripts/zero.py. No MLX dependency."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, nn, random

from . import game, network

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


def outcome_targets(rows):
    """Seven tile milestones and 50-move survival, including early victories."""
    ranks = rows[:, 30:31]
    survive = (rows[:, 31:32] > 50) | (ranks == 15)
    return jnp.concatenate([ranks >= jnp.arange(9, 16), survive], axis=1)


def pairwise_policy_loss(logits, labels, legal):
    """Rank the one-hot teacher choice above each other legal move."""
    winner = (logits * labels).sum(1, keepdims=True)
    rivals = legal & (labels == 0)
    penalties = jnp.where(rivals, nn.softplus(logits - winner), 0.0)
    return (penalties.sum(1) / jnp.maximum(1, rivals.sum(1))).mean()


def outcome_loss(w, rows, mode):
    """Retain policy distillation. Neither score column contributes a gradient."""
    logits, y = network.forward(w, rows[:, :26])
    if mode == "pairwise":
        return pairwise_policy_loss(logits, rows[:, 26:30], rows[:, 22:26] == 0)
    policy = -(nn.log_softmax(logits) * rows[:, 26:30]).sum(1)
    if mode == "policy":
        return policy.mean()
    if mode == "win":
        logit = y[:, 6]
        binary = nn.softplus(logit) - (rows[:, 30] == 15) * logit
    elif mode == "multi":
        binary = (nn.softplus(y[:, :8]) - outcome_targets(rows) * y[:, :8]).mean(1)
    else:
        raise ValueError(mode)
    return (policy + 0.25 * binary).mean()


def scalar_terms(w, rows):
    """Visit cross-entropy and MSE on normalized final score or future gain."""
    logits, value = network.forward(w, rows[:, :26])
    if value.shape[-1] != 1:
        raise ValueError("expected one scalar output")
    policy = -(nn.log_softmax(logits) * rows[:, 26:30]).sum(1)
    target = (
        rows[:, 33] / game.gain_scale(rows)
        if network.discounted_gain(w)
        else rows[:, 32] / game.SCORE_SCALE
    )
    return policy, jnp.square(value[:, 0] - target)


def loss_terms(w, rows, *, aux_count=8):
    logits, y = network.forward(w, rows)

    def ce(logits, target):
        return -(nn.log_softmax(logits) * target).sum(1)

    policy = ce(logits, rows[:, 26:30])
    gain = ce(y[:, 8:33], score_targets(rows[:, 33]))
    final = ce(y[:, 33:], score_targets(rows[:, 32]))
    if aux_count not in (8, 7, 0):
        raise ValueError("choose all, tile-only or no auxiliary targets")
    if aux_count:
        targets = outcome_targets(rows)[:, :aux_count]
        logits = y[:, :aux_count]
        # Keep each remaining label at its original weight when dropping survival.
        aux = (nn.softplus(logits) - targets * logits).sum(1) / 8
    else:
        aux = jnp.zeros_like(policy)
    return policy, gain, final, aux


def loss(w, rows):
    policy, gain, final, aux = loss_terms(w, rows)
    return (policy + gain + 0.5 * final + 0.25 * aux).mean()


@partial(jax.jit, static_argnames=("batch", "steps"))
def train(
    weights, replay, key, lr, batch, steps, valid_rows=None, *, start_fraction=1.0
):
    """Reset Adam per cycle. Sample fixed-run strata or the valid rolling prefix."""
    zeros = jax.tree.map(jnp.zeros_like, weights)
    counts = [batch // len(replay)] * len(replay)
    counts[0] += batch - sum(counts)
    if min(counts) < 1:
        raise ValueError("training batch is smaller than the replay window")

    def sample(key, t):
        keys = random.split(random.fold_in(key, t), len(replay) + 1)
        if valid_rows is not None:
            # A single padded, rolling replay. Never sample the padding.
            rows = replay[0][random.randint(keys[0], (batch,), 0, valid_rows)]
        else:
            rows = jnp.concatenate(
                [
                    pool[random.randint(k, (n,), 0, len(pool))]
                    for k, n, pool in zip(keys[:-1], counts, replay)
                ]
            )
        return rows, keys[-1]

    (weights, _, _), stats = scan_updates(
        (weights, zeros, zeros),
        sample,
        key,
        lr,
        steps,
        jnp.arange(1, steps + 1),
        start_fraction=start_fraction,
    )
    return weights, stats


def scan_updates(
    state, sample, key, lr, steps, ticks, *, adam_offset=0, start_fraction=1.0
):
    """Run given 1-based update numbers, retaining Adam state across blocks."""
    transforms = jnp.asarray(permutations())

    def update(carry, t):
        w, m, v = carry
        rows, transform_key = sample(key, t)
        rows = rows[:, transforms[random.randint(transform_key, (), 0, 8)]]
        cost, grad = jax.value_and_grad(loss)(w, rows)
        norm = jnp.sqrt(sum((g * g).sum() for g in jax.tree.leaves(grad)))
        grad = jax.tree.map(lambda g: g / jnp.maximum(1.0, norm), grad)
        m = jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, m, grad)
        v = jax.tree.map(lambda a, g: 0.999 * a + 0.001 * g * g, v, grad)
        # Bias correction follows the optimizer age. Sampling and LR follow local ticks.
        age = t + adam_offset
        rate = start_fraction - (start_fraction - 0.2) * t / steps
        scale = lr * jnp.sqrt(1 - 0.999**age) / (1 - 0.9**age) * rate
        w = jax.tree.map(lambda p, a, b: p - scale * a / (jnp.sqrt(b) + 1e-8), w, m, v)
        return (w, m, v), jnp.stack([cost, norm])

    return lax.scan(update, state, ticks)


def read(path):
    with path.open("rb") as f:
        if f.read(len(HEADER)) != HEADER:
            raise ValueError(f"wrong replay format in {path}")
    rows = np.memmap(path, dtype="<f4", mode="r", offset=len(HEADER)).reshape(-1, 34)
    if not len(rows) or rows[-1, 31] != 1:
        raise ValueError(f"truncated replay in {path}")
    return rows


def relabel(rows, count, gamma, *, tiered=False):
    """Reconstruct discounted gains from pre-move boards and terminal scores."""
    ends = np.flatnonzero(rows[:, 31] == 1)
    if len(ends) != count or not len(ends) or ends[-1] != len(rows) - 1:
        raise ValueError("inconsistent episode boundaries")
    starts = np.r_[0, ends[:-1] + 1]
    if not np.array_equal(
        rows[:, 31], np.repeat(ends + 1, ends - starts + 1) - np.arange(len(rows))
    ):
        raise ValueError("incomplete replay episode")
    # Never write through to the source run. Work backwards across all games
    # together and use the saved final score for each game's last move.
    out = np.array(rows, copy=True)
    points = game.POINTS[out[:, :16].astype(np.int32)].sum(axis=1, dtype=np.float32)
    out[:-1, 33] = np.diff(points)
    out[ends, 33] = out[ends, 32] - points[ends]
    if tiered:
        if gamma != game.GAIN_DISCOUNT:
            raise ValueError("unexpected base discount for scheduled returns")
        discounts = game.tiered_discount(out[:, :16], np)
    idx = ends
    while len(idx):
        active = idx > starts
        starts = starts[active]
        idx = idx[active] - 1
        factor = discounts[idx] if tiered else np.float32(gamma)
        out[idx, 33] += factor * out[idx + 1, 33]
    return out


class Window:
    """Rolling replay of the last N complete games, including prior fixed runs."""

    def __init__(self, games):
        self.games = games
        self.pools = []

    def add(self, path, count, *, discount=None):
        rows = read(path)
        if len(rows) < count:
            raise ValueError(f"too few positions in {path}")
        if discount is not None:
            rows = relabel(rows, count, discount)
        self.pools.append((rows, count))
        excess = sum(n for _, n in self.pools) - self.games
        while excess > 0:
            old, n = self.pools.pop(0)
            if n > excess:
                ends = np.flatnonzero(old[:, 31] == 1)
                if len(ends) != n:
                    raise ValueError("inconsistent replay game count")
                self.pools.insert(0, (old[ends[excess - 1] + 1 :], n - excess))
            excess -= n

    def device(self):
        # Round to 2M rows (~272 MiB) to reuse compiled updates when episode
        # lengths fluctuate. Sampling is uniform over positions in the window.
        size = sum(len(pool) for pool, _ in self.pools)
        unit = min(2**21, 1 << (size - 1).bit_length())
        host = np.zeros((((size + unit - 1) // unit) * unit, 34), dtype="f")
        pos = 0
        for pool, _ in self.pools:
            host[pos : pos + len(pool)] = pool
            pos += len(pool)
        return (jax.device_put(host),), size
