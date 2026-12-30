"""Small 4x4 policy/value models for the frozen-replay experiment."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, nn

HEADS = 4


def offsets():
    # Signed query-to-key offsets. Reserve three IDs for the global token.
    xy = np.indices((4, 4)).reshape(2, -1)
    dr, dc = xy[:, None, :] - xy[:, :, None]
    rel = np.empty((17, 17), dtype="i")
    rel[1:, 1:] = (dr + 3) * 7 + dc + 3
    rel[0, 1:] = 49
    rel[1:, 0] = 50
    rel[0, 0] = 51
    return rel


def initialize(seed, kind):
    if kind == "lines":
        from . import line_model

        return line_model.initialize(seed)
    gated = kind in ("gated", "both")
    rms = kind in ("rms", "both")
    if not (gated or rms) and kind not in (
        "transformer",
        "hybrid",
        "hybrid-268k",
        "transformer-268k",
    ):
        raise ValueError(kind)
    channels, width, ff = (64, 96, 240) if kind == "hybrid-268k" else (44, 64, 192)
    depth = 2 if kind.startswith("hybrid") else 3
    if kind == "transformer-268k" or gated or rms:
        # Four attention blocks with exactly the hybrid's total parameter count.
        width, ff, depth = 96, 136, 4
        if gated:
            # SwiGLU needs three projections instead of two. Keep width aligned
            # for BF16 matmuls and total parameter count within 1.2%.
            ff = 88
    rng = np.random.default_rng(seed)

    def rand(shape, scale):
        return (rng.standard_normal(shape) * scale).astype("f")

    def dense(i, o, std=None):
        return (rand((i, o), std or i**-0.5), np.zeros(o, "f"))

    def norm(n=width):
        if rms:
            return (np.ones(n, "f"),)
        return (np.ones(n, "f"), np.zeros(n, "f"))

    def conv(i, o):
        return (rand((o, 3, 3, i), (2 / (9 * i)) ** 0.5), np.zeros(o, "f"))

    def block():
        return {
            "ln": norm(),
            "qkv": dense(width, 3 * width),
            "out": dense(width, width),
            "bias": np.zeros((HEADS, 52), "f"),
            "ln2": norm(),
            "up": dense(width, ff * (2 if gated else 1)),
            "down": dense(ff, width),
        }

    hybrid = kind.startswith("hybrid")
    if hybrid:
        stem = {
            "convs": (
                conv(16, channels),
                conv(channels, channels),
                conv(channels, channels),
            ),
            "norms": (norm(channels), norm(channels), norm(channels)),
            "project": dense(channels, width),
        }
    else:
        stem = {"tile": rand((16, width), 0.5)}
    head = dense(width, 62, 0.005)
    k = np.arange(25, dtype="f")
    head[1][12:] = np.r_[-0.12 * (k - 6) ** 2, -0.12 * (k - 9) ** 2]
    return jax.device_put(
        {
            "stem": stem,
            "position": rand((16, width), 0.2),
            "context": dense(21, width),
            "blocks": tuple(block() for _ in range(depth)),
            "norm": norm(),
            "head": head,
        }
    )


def mixed(w):
    """Compute view only. Preserve FP32 parameters for Adam, EMA and storage."""
    if "lines" in w:
        from . import line_model

        return line_model.mixed(w)

    def kernel(pair):
        return (pair[0].astype(jnp.bfloat16), pair[1])

    stem = w["stem"]
    if "convs" in stem:
        stem = {
            **stem,
            "convs": tuple(map(kernel, stem["convs"])),
            "project": kernel(stem["project"]),
        }
    blocks = tuple(
        {**b, **{k: kernel(b[k]) for k in ("qkv", "out", "up", "down")}}
        for b in w["blocks"]
    )
    return {
        **w,
        "stem": stem,
        "blocks": blocks,
        "head": kernel(w["head"]),
        "context": kernel(w["context"]),
    }


def linear(x, p):
    return (x.astype(p[0].dtype) @ p[0]).astype(jnp.float32) + p[1]


def normalize(x, p):
    if len(p) == 1:
        return x * lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-5) * p[0]
    x = x - x.mean(-1, keepdims=True)
    return x * lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-5) * p[0] + p[1]


@jax.custom_jvp
def lookup(table, ids):
    """Gather in the forward pass, avoid unordered GPU scatter-add in backward."""
    return table[ids]


@lookup.defjvp
def lookup_tangent(primals, tangents):
    table, ids = primals
    dt, _ = tangents
    # Repeated tiles and relative offsets share embedding rows. Express the
    # Jacobian via one-hot rows so its transpose is a dense reduction.
    tangent = jnp.matmul(
        nn.one_hot(ids, table.shape[0]), dt, precision=lax.Precision.HIGHEST
    )
    return lookup(table, ids), tangent


def encode(stem, board):
    if "tile" in stem:
        return lookup(stem["tile"], board)

    def conv(x, i):
        w, b = stem["convs"][i]
        return (
            lax.conv_general_dilated(
                x.astype(w.dtype),
                w,
                (1, 1),
                "SAME",
                dimension_numbers=("NHWC", "OHWI", "NHWC"),
            ).astype(jnp.float32)
            + b
        )

    def act(x, i):
        return nn.relu(normalize(x, stem["norms"][i]))

    x = conv(nn.one_hot(board, 16).reshape(-1, 4, 4, 16), 0)
    x = x + conv(act(conv(act(x, 0), 1), 1), 2)
    return linear(act(x, 2).reshape(-1, 16, x.shape[-1]), stem["project"])


def forward(w, rows):
    if "lines" in w:
        from . import line_model

        return line_model.forward(w, rows)
    board = encode(w["stem"], rows[:, :16].astype("i")) + w["position"]
    ctx = jnp.concatenate(
        [nn.one_hot(rows[:, 16].astype("i"), 16), rows[:, 17:22]], axis=1
    )
    x = jnp.concatenate([linear(ctx, w["context"])[:, None, :], board], axis=1)
    width = x.shape[-1]
    rel = jnp.asarray(offsets())
    for b in w["blocks"]:
        h = normalize(x, b["ln"])
        qkv = linear(h, b["qkv"]).reshape(-1, 17, 3, HEADS, width // HEADS)
        dtype = b["qkv"][0].dtype
        q, k, v = qkv.astype(dtype).transpose(2, 0, 3, 1, 4)
        logits = (q @ k.swapaxes(-1, -2)).astype(jnp.float32) * (
            width // HEADS
        ) ** -0.5 + lookup(b["bias"].T, rel).transpose(2, 0, 1)
        attended = (
            (nn.softmax(logits).astype(dtype) @ v)
            .transpose(0, 2, 1, 3)
            .reshape(-1, 17, width)
        )
        x = x + linear(attended, b["out"])
        hidden = linear(normalize(x, b["ln2"]), b["up"])
        if hidden.shape[-1] == 2 * b["down"][0].shape[0]:
            gate, values = jnp.split(hidden, 2, -1)
            hidden = nn.silu(gate) * values
        else:
            hidden = nn.gelu(hidden)
        x = x + linear(hidden, b["down"])
    y = linear(normalize(x[:, 0], w["norm"]), w["head"])
    return jnp.where(rows[:, 22:26] > -1000, y[:, :4], -1e6), y[:, 4:]
