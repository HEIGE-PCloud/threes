"""D4-equivariant row and column network for the Threes offline comparison.

Each line MLP reads four cells in swipe order. Rotations and reflections
permute these views, so sharing weights and combining the messages at their
original cells preserves the symmetry without evaluating eight whole boards.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import nn

from .attention import linear, lookup, normalize


def initialize(
    seed,
    *,
    depth=3,
    width=32,
    line_hidden=224,
    cell_hidden=None,
    scalar_score=False,
    discounted_gain=False,
    policy_hidden=0,
    value_hidden=0,
):
    if cell_hidden is None:
        cell_hidden = 4 * width
    if min(depth, width, line_hidden, cell_hidden) < 1:
        raise ValueError("positive line dimensions required")
    if min(policy_hidden, value_hidden) < 0 or (value_hidden and not scalar_score):
        raise ValueError("invalid hidden dimensions for Swipe-Line heads")
    if discounted_gain and not scalar_score:
        raise ValueError("discounted gain requires the scalar head")
    rng = np.random.default_rng(seed)

    def dense(i, o, std=None):
        k = rng.normal(0, std or i**-0.5, (i, o)).astype("f")
        return k, np.zeros(o, "f")

    def norm(n):
        return np.ones(n, "f"), np.zeros(n, "f")

    def block():
        return {
            "ln": norm(width),
            "read": dense(4 * width, line_hidden),
            "write": dense(line_hidden, 4 * width),
            "ln2": norm(width),
            "up": dense(width, cell_hidden),
            "down": dense(cell_hidden, width),
        }

    value = dense(160, 1 if scalar_score else 58, 0.005)
    if not scalar_score:
        k = np.arange(25, dtype="f")
        value[1][8:] = np.concatenate([-0.12 * (k - 6) ** 2, -0.12 * (k - 9) ** 2])
    weights = {
        "lines": rng.normal(0, 0.5, (16, width)).astype("f"),
        "context": dense(21, width),
        "blocks": tuple(block() for _ in range(depth)),
        "norm": norm(width),
        "pool": dense(4 * width, 96),
        "direction": dense(3 * 96, 160),
        "out_norm": norm(160),
        "policy": dense(160, 1, 0.005),
        "value": value,
    }
    # Build optional branches last to keep the original seeded trunk identical.
    for name, size in (("policy", policy_hidden), ("value", value_hidden)):
        if size:
            weights[name + "_hidden"] = dense(160, size)
            weights[name] = dense(size, 1, 0.005)
    if discounted_gain:
        # A distinct tree key tags the target through jit, EMA and checkpoint
        # restore. The initial tensors and parameter count are identical to V7.
        weights["gain"] = weights.pop("value")
    return jax.device_put(weights)


def mixed(w):
    """Cast only dense kernels. Embeddings, normalization and biases stay FP32."""
    view = jax.tree.map(lambda v: v.astype(jnp.bfloat16) if v.ndim == 2 else v, w)
    return {**view, "lines": w["lines"]}


def _ordered(x):
    # Destination first. The U,D,L,R order agrees with learn.permutations().
    cols = x.swapaxes(1, 2)
    views = jnp.stack((cols, cols[:, :, ::-1], x, x[:, :, ::-1]), axis=1)
    return views.reshape(x.shape[0], 4, 4, 4 * x.shape[-1])


def _exchange(msg):
    # Reverse each line permutation before combining at cell intersections.
    up, down, left, right = msg.reshape(len(msg), 4, 4, 4, -1).swapaxes(0, 1)
    vertical = (up + down[:, :, ::-1]).swapaxes(1, 2)
    horizontal = left + right[:, :, ::-1]
    return (vertical + horizontal) * 0.5


def _parallel_pool(x):
    # A reflection can reverse parallel lines. Keep the reduction order
    # identical under reversal, including when using low precision.
    return ((x[:, :, 0] + x[:, :, 3]) + (x[:, :, 1] + x[:, :, 2])) * 0.25


def _pool(x, query):
    if query is None:
        return _parallel_pool(x)
    # A shared query per head respects rotations and reflections. Use the
    # same reduction order as the mean to keep reversal exact in BF16.
    heads = x.reshape(*x.shape[:-1], 4, -1)
    score = (heads * query.reshape(4, -1)).sum(-1)
    mass = jnp.exp(score - score.max(2, keepdims=True))
    weights = mass / _parallel_pool(mass)[:, :, None]
    return _parallel_pool((heads * weights[..., None]).reshape(x.shape))


def _pass(x, b):
    lines = _ordered(normalize(x, b["ln"]))
    x = x + _exchange(linear(nn.gelu(linear(lines, b["read"])), b["write"]))
    x = x + linear(nn.gelu(linear(normalize(x, b["ln2"]), b["up"])), b["down"])
    if "attention" in b:
        from .line_capacity import attend

        x = attend(x, b["attention"])
    return x


def _direction_inputs(w, rows):
    tiles = rows[:, :16].astype("i").reshape(-1, 4, 4)
    ctx = jnp.concatenate(
        [nn.one_hot(rows[:, 16].astype("i"), 16), rows[:, 17:22]], axis=1
    )
    x = lookup(w["lines"], tiles) + linear(ctx, w["context"])[:, None, None, :]
    for b in w["blocks"]:
        x = _pass(x, b)
    if "repeat_gate" in w:
        # One more pass through the last two blocks with tied weights.
        refined = x
        for b in w["blocks"][-2:]:
            refined = _pass(refined, b)
        x = x + jnp.tanh(w["repeat_gate"]) * (refined - x)

    x = normalize(x, w["norm"])
    if "recurrent" in w:
        from .line_reasoning import recurrent

        x = recurrent(x, w["blocks"], w["recurrent"])
    lines = _ordered(x)
    lanes = nn.gelu(linear(lines, w["pool"]))
    h = _pool(lanes, w.get("pool_query"))
    # Describe each direction by itself, its opposite and the other axis.
    axes = h.reshape(len(h), 2, 2, -1)
    opposite = axes[:, :, ::-1].reshape(h.shape)
    other = jnp.repeat((axes[:, ::-1, 0] + axes[:, ::-1, 1]) * 0.5, 2, axis=1)
    features = jnp.concatenate([h, opposite, other], axis=-1)
    hidden = normalize(nn.gelu(linear(features, w["direction"])), w["out_norm"])
    return hidden, lanes, lines


def direction_features(w, rows):
    """One shared 160-dimensional representation per U, D, L, R action."""
    return _direction_inputs(w, rows)[0]


def policy_logits(w, hidden, rows, lanes=None, lines=None):
    policy = hidden
    if "policy_hidden" in w:
        policy = nn.gelu(linear(hidden, w["policy_hidden"]))
    logits = linear(policy, w["policy"])[..., 0]
    if "lane_policy" in w:
        from .line_capacity import lane_scores

        if lanes is None:
            raise ValueError("ordered lane features required")
        logits = logits + lane_scores(lanes, w["lane_policy"])
    if "action" in w:
        from .line_reasoning import action_scores

        if lines is None:
            raise ValueError("oriented cells required")
        logits = logits + action_scores(lines, w)
    if "latent" in w:
        from .line_reasoning import latent_scores

        logits = logits + latent_scores(hidden, w["latent"])
    return jnp.where(rows[:, 22:26] > -1000, logits, -1e6)


def forward(w, rows):
    hidden, lanes, lines = _direction_inputs(w, rows)
    logits = policy_logits(w, hidden, rows, lanes, lines)
    value = hidden
    if "value_hidden" in w:
        # Transform each direction before pooling so the score can depend on
        # differences between directions while remaining invariant under D4.
        value = nn.gelu(linear(hidden, w["value_hidden"]))
    pooled = ((value[:, 0] + value[:, 1]) + (value[:, 2] + value[:, 3])) * 0.25
    head = w["gain"] if "gain" in w else w["value"]
    return logits, linear(pooled, head)
