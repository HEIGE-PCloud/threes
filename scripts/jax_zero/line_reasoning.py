"""Policy-only students. The extra computation uses public features only."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import nn

from . import line_capacity, line_model
from .attention import linear, normalize

STUDENTS = ("base", "recurrent", "action", "latent")
ROUNDS = 3
DEPTH = 3


def initialize(teacher, student, seed):
    w = line_capacity.expand(teacher, "base")
    if student == "base":
        return w
    rng = np.random.default_rng(seed)

    def dense(i, o, *, zero=False):
        kernel = (
            np.zeros((i, o), "f")
            if zero
            else rng.normal(0, i**-0.5, (i, o)).astype("f")
        )
        return kernel, np.zeros(o, "f")

    def norm(d):
        return np.ones(d, "f"), np.zeros(d, "f")

    if student == "recurrent":
        addition = {
            "input": dense(48, 48),
            "gate": dense(96, 48),
            "state": norm(48),
            "out": dense(48, 48, zero=True),
        }
    elif student == "action":
        addition = {
            "edge": rng.normal(0, 0.5, (4, 48)).astype("f"),
            "condition": dense(192, 96),
            "state": norm(48),
            "out": dense(96, 1, zero=True),
        }
    elif student == "latent":
        addition = {
            "embed": dense(160, 48),
            "dynamics": dense(48 + 48 + 3, 80),
            "project": dense(80, 48),
            "state": norm(48),
            "prior": dense(48, 1),
            "out": dense(48, 2, zero=True),
        }
    else:
        raise ValueError(student)
    return {**w, student: jax.device_put(addition)}


def recurrent(x, blocks, params):
    """Gated refinement with repeated access to the initial cell encoding."""
    injection = linear(x, params["input"])
    h = x
    for _ in range(ROUNDS):
        candidate = h + injection
        for block in blocks[-2:]:
            candidate = line_model._pass(candidate, block)
        candidate = normalize(candidate, params["state"])
        gate = nn.sigmoid(linear(jnp.concatenate([x, h], -1), params["gate"]))
        h = h + gate * (candidate - h)
    return x + linear(h - x, params["out"])


def action_scores(lines, w):
    """Four independent conditioned boards, each oriented towards the left."""
    p = w["action"]
    # In each orientation reflection only reverses the four parallel lanes.
    # Distance from the destination and a learned line transform modulate
    # every cell *before* the two full, shared board passes.
    shift, scale = jnp.split(linear(lines, p["condition"]), 2, axis=-1)
    x = lines.reshape(len(lines), 4, 4, 4, 48)
    x = x * (1 + jnp.tanh(scale[..., None, :])) + shift[..., None, :] + p["edge"]
    x = x.reshape(-1, 4, 4, 48)
    for block in w["blocks"][-2:]:
        x = line_model._pass(x, block)
    lanes = normalize(x, p["state"]).reshape(len(lines), 4, 4, 192)
    summary = line_model._parallel_pool(nn.gelu(linear(lanes, w["pool"])))
    return linear(summary, p["out"])[..., 0]


def backup(q, prior):
    """Differentiable soft action selection, reducing siblings in axis pairs."""
    mass = jnp.exp(nn.log_softmax(q + prior, axis=-1))
    values = mass * q
    return (values[..., 0] + values[..., 1]) + (values[..., 2] + values[..., 3])


def latent_scores(hidden, p, depth=DEPTH):
    """Unroll a learned four-way tree, then back up latent returns.

    No game engine calls. The 4, 16 and 64 states are learned features, with
    chance integrated implicitly. Predicted continuation preferences can
    suppress branches. Only real root legality is known.
    """
    if depth < 1:
        raise ValueError(depth)
    actions = jnp.arange(4)
    relative = jnp.where(
        actions[:, None] == actions,
        0,
        jnp.where(actions[:, None] // 2 == actions // 2, 1, 2),
    )
    relation = nn.one_hot(relative, 3)
    tokens = nn.gelu(linear(hidden, p["embed"]))
    h = tokens
    parents = []
    for _ in range(depth - 1):
        # Nodes in breadth-first order, last action varying fastest.
        b, n, d = h.shape
        left = jnp.broadcast_to(h[:, :, None], (b, n, 4, d))
        right = jnp.broadcast_to(tokens[:, None], left.shape)
        rel = jnp.broadcast_to(jnp.tile(relation, (n // 4, 1, 1)), (b, n, 4, 3))
        features = jnp.concatenate([left, right, rel], -1)
        delta = linear(nn.gelu(linear(features, p["dynamics"])), p["project"])
        parents.append(h)
        h = normalize((left + delta).reshape(b, n * 4, d), p["state"])
    reward, value = jnp.moveaxis(linear(h, p["out"]), -1, 0)
    q = reward + value
    for parent in reversed(parents):
        prior = linear(h, p["prior"])[..., 0]
        shape = (*parent.shape[:2], 4)
        q = linear(parent, p["out"])[..., 0] + backup(
            q.reshape(shape), prior.reshape(shape)
        )
        h = parent
    return q
