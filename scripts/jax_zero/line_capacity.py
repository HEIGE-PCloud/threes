"""Policy-preserving expansions of the frozen Gen 12 Swipe-Line network."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import nn

from .attention import linear, normalize

SEED = 190103
# Line hidden units, cell hidden units, policy hidden units, attention passes.
# Keep residual channels and the number of passes identical for every arm.
ARMS = {
    "base": (352, 192, 64, ()),
    "2m": (736, 384, 128, ()),
    "head": (352, 192, 184, ()),
    "attention": (352, 192, 64, (3, 6)),
    "4m": (1488, 768, 256, ()),
    "lanes": (352, 192, 64, ()),
    "hybrid": (352, 192, 128, (4,)),
    "8m": (3008, 1536, 512, ()),
}


def offsets():
    """Ten cell-pair classes, invariant under every symmetry of the board."""
    cells = np.indices((4, 4)).reshape(2, 16)
    lo, hi = np.sort(np.abs(cells[:, :, None] - cells[:, None, :]), axis=0)
    return (hi * (hi + 1) // 2 + lo).astype("i")


def attend(x, w):
    # Content-dependent messages between all 16 cells. A spatial bias can
    # distinguish a neighbor along a line from a diagonal at the same L1 distance.
    seq = normalize(x.reshape(len(x), 16, 48), w["norm"])
    qkv = linear(seq, w["qkv"]).reshape(len(x), 16, 3, 4, 12)
    q, k, v = qkv.transpose(2, 0, 3, 1, 4)
    bias = w["relative"][jnp.asarray(offsets())].transpose(2, 0, 1)
    score = (q @ k.swapaxes(-1, -2)) * (12**-0.5) + bias
    h = (nn.softmax(score) @ v).transpose(0, 2, 1, 3).reshape(x.shape)
    return x + linear(h, w["out"])


def lane_scores(lanes, w):
    """Score all four parallel lines together before averaging away their order."""

    def score(x):
        h = nn.gelu(linear(x.reshape(len(x), 4, -1), w["read"]))
        return linear(h, w["out"])[..., 0]

    return (score(lanes) + score(lanes[:, :, ::-1])) * 0.5


def expand(base, name):
    """Keep the original policy, and train each student with fresh Adam state."""
    line, cell, head, passes = ARMS[name]
    if len(base["blocks"]) != 6 or base["lines"].shape != (16, 48):
        raise ValueError("expected the six-block Swipe-Line trunk")
    w = jax.tree.map(np.asarray, base)

    def dense(rng, i, o, zero=False):
        k = (
            np.zeros((i, o), "f")
            if zero
            else rng.normal(0, i**-0.5, (i, o)).astype("f")
        )
        return k, np.zeros(o, "f")

    def widen(weights, up, down, size, seed):
        # Sample new incoming weights independently, with zero outgoing weights.
        # The old logits are preserved and new units get distinct gradients.
        k, b = weights[up]
        v, d = weights[down]
        extra = size - len(b)
        if extra == 0:
            return
        rng = np.random.default_rng([SEED, seed])
        extra_k = rng.normal(0, len(k) ** -0.5, (extra, len(k))).astype("f").T
        weights[up] = np.concatenate([k, extra_k], 1), np.pad(b, (0, extra))
        weights[down] = np.pad(v, ((0, extra), (0, 0))), d

    for i, block in enumerate(w["blocks"], start=1):
        widen(block, "read", "write", line, i)
        widen(block, "up", "down", cell, 10 + i)
        if i in passes:
            rng = np.random.default_rng([SEED, 20 + i])
            block["attention"] = {
                "norm": (np.ones(48, "f"), np.zeros(48, "f")),
                "qkv": dense(rng, 48, 144),
                "relative": np.zeros((10, 4), "f"),
                "out": dense(rng, 48, 48, zero=True),
            }
    widen(w, "policy_hidden", "policy", head, 30)
    if name == "lanes":
        rng = np.random.default_rng([SEED, 40])
        w["lane_policy"] = {
            "read": dense(rng, 384, 48),
            "out": dense(rng, 48, 1, zero=True),
        }
    # All models spend the same 161 parameters on a zero value placeholder.
    # These exports are for greedy inference only. V8 itself is never modified.
    del w["value_hidden"]
    w["gain"] = (np.zeros((160, 1), "f"), np.zeros(1, "f"))
    return jax.device_put(w)
