"""Frozen directional features and shared policy corrections, including JAX tree inference."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import game, line_model, rollout, search

ARMS = ("mlp", "hidden", "raw", "both")
DEPTH = 6
LEAVES = 31
TREES = 256
SEED = 192734


def raw_features(rows):
    """Point every swipe towards the first cell, then canonicalize the reflection."""
    lines = rows[:, jnp.asarray(game.LINES)]
    a = lines.reshape(len(rows), 4, 16)
    b = lines[:, :, ::-1].reshape(a.shape)
    first = jnp.argmax(a != b, axis=2, keepdims=True)
    flip = jnp.take_along_axis(a - b, first, axis=2) > 0
    context = jnp.broadcast_to(rows[:, None, 16:22], (*a.shape[:2], 6))
    return jnp.concatenate([jnp.where(flip, b, a), context], axis=2)


def features(net, rows):
    h = line_model.direction_features(net, rows)
    return h, line_model.policy_logits(net, h, rows)


def inputs(arm, h, raw):
    if arm in ("hidden", "mlp"):
        return h
    if arm == "raw":
        return raw
    if arm != "both":
        raise ValueError(arm)
    return jnp.concatenate([h, raw], axis=-1)


def mlp_init(width):
    rng = np.random.default_rng(SEED)
    return (
        rng.normal(0, width**-0.5, (width, 128)).astype("f"),
        np.zeros(128, "f"),
        np.zeros(128, "f"),
    )


def mlp(w, x):
    kernel, bias, output = w
    return jax.nn.gelu(x @ kernel + bias) @ output


def objective(w, x, base, target):
    logp = jax.nn.log_softmax(base + mlp(w, x))
    return -jnp.mean((target * logp).sum(-1))


@partial(jax.jit, static_argnames=("steps", "batch"))
def block(state, train, *, steps=250, batch=2048):
    def step(carry, _):
        w, m, v, t = carry
        t = t + 1
        key = jax.random.fold_in(jax.random.key(SEED), t)
        ix = jax.random.randint(key, (batch,), 0, len(train[0]))
        cost, g = jax.value_and_grad(objective)(w, *(a[ix] for a in train))
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b**2, v, g)
        rate = 0.001 * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        w = jax.tree.map(lambda a, b, c: a - rate * b / (jnp.sqrt(c) + 1e-8), w, m, v)
        return (w, m, v, t), cost

    return jax.lax.scan(step, state, None, length=steps)


def derivatives(base, target, correction):
    """Grouped multinomial loss. Each tree sees one row per move, in board order."""
    z = base + correction.reshape(base.shape).astype("f")
    z -= z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    # Twice the diagonal majorizes the softmax Hessian. Illegal moves have zero weight.
    return (z - target).ravel(), (2 * z * (1 - z)).ravel()


class Forest(NamedTuple):
    feature: jax.Array
    threshold: jax.Array
    left: jax.Array
    right: jax.Array
    value: jax.Array


def compile_forest(model):
    """Translate numeric LightGBM splits to exact <= comparisons on FP32 features."""
    trees = model.dump_model()["tree_info"]
    size = 2 * LEAVES - 1
    count = len(trees)
    feature = np.zeros((count, size), "i")
    left = np.zeros_like(feature)
    right = np.zeros_like(feature)
    threshold = np.zeros(feature.shape, "f")
    value = np.zeros_like(threshold)

    def write(t, node, depth, indices):
        idx = next(indices)
        if "leaf_value" in node:
            left[t, idx] = right[t, idx] = idx
            value[t, idx] = node["leaf_value"]
        else:
            if node["decision_type"] != "<=" or depth >= DEPTH:
                raise ValueError("unsupported tree")
            feature[t, idx] = node["split_feature"]
            cutoff = float(node["threshold"])
            f = np.float32(cutoff)
            if float(f) > cutoff:
                f = np.nextafter(f, np.float32(-np.inf))
            threshold[t, idx] = f
            left[t, idx] = write(t, node["left_child"], depth + 1, indices)
            right[t, idx] = write(t, node["right_child"], depth + 1, indices)
        return idx

    for t, tree in enumerate(trees):
        write(t, tree["tree_structure"], 0, iter(range(size)))
    return Forest(feature, threshold, left, right, value)


def forest(w, x):
    rows = x.reshape(-1, x.shape[-1])
    tree = jnp.arange(len(w.feature))[None, :]
    ix = jnp.zeros((len(rows), len(w.feature)), "i")
    for _ in range(DEPTH):
        col = w.feature[tree, ix]
        le = rows[jnp.arange(len(rows))[:, None], col] <= w.threshold[tree, ix]
        ix = jnp.where(le, w.left[tree, ix], w.right[tree, ix])
    return w.value[tree, ix].sum(1).reshape(x.shape[:-1])


def corrected(net, weights, rows, arm):
    h, logits = features(net, rows)
    if arm != "base":
        x = inputs(arm, h, raw_features(rows))
        delta = mlp(weights, x) if arm == "mlp" else forest(weights, x)
        logits = jnp.where(rows[:, 22:26] == 0, logits + delta, -1e6)
    return jax.nn.softmax(logits)


@partial(jax.jit, static_argnames=("arm",))
def chunk(stream, net, weights, arm):
    def decide(model, states, keys, sims):
        legal = jax.vmap(game.actions)(states.board)[0]
        obs = jax.vmap(game.observation)(states, legal)
        p = corrected(model, weights, obs, arm)
        return search.Result(obs, p, search.last_max(p), None, None)

    def step(s, _):
        s, events = rollout.advance(
            s, net, 0, game.GAIN_DISCOUNT, False, refill=False, frozen_search=decide
        )
        return s, (events.done, events.points, events.rank)

    return jax.lax.scan(step, stream, None, length=16)


def play(net, weights, arm, seed, count, progress):
    stream = rollout.start(jnp.uint32(seed), count)
    games = np.zeros((count, 4), np.int64)
    games[:, 0] = seed + np.arange(count)
    for turn in range(0, 20000, 16):
        stream, events = chunk(stream, net, weights, arm)
        done, score, rank = jax.device_get(events)
        lanes = np.flatnonzero(done.any(0) & (games[:, 1] == 0))
        first = done[:, lanes].argmax(0)
        games[lanes, 1] = turn + 1 + first
        games[lanes, 2] = score[first, lanes]
        games[lanes, 3] = rank[first, lanes]
        n = int(np.count_nonzero(games[:, 1]))
        if turn % 512 == 0 or n == count:
            progress(
                "Zero-search games", arm=arm, moves=turn + 16, finished=n, games=count
            )
        if n == count:
            return games
    raise ValueError("unfinished deals")
