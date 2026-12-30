"""Opt-in Transformer inference experiments. Pass the variant as a JIT static arg.

All variants take attention.mixed weights, return the same two arrays as
attention.forward and leave the optimizer and checkpoint format untouched.
"""

import jax
import jax.numpy as jnp
from jax import nn

from .attention import HEADS, linear, normalize, offsets

VARIANTS = ("global", "lookup", "fused", "exact", "fused_bf16", "all_fused")


def _first_qkv(w, tiles, context, b):
    # The first pre-norm and projection see a single tile and its position.
    # There are just 256 such inputs, independent of the batch and context.
    cells = w["position"][:, None, :] + w["stem"]["tile"][None, :, :]
    table = linear(normalize(cells, b["ln"]), b["qkv"])
    board = table[jnp.arange(16), tiles]
    ctx = linear(normalize(context, b["ln"]), b["qkv"])
    return jnp.concatenate([ctx[:, None, :], board], axis=1)


def _attention(qkv, bias, last):
    # The final readout consumes only token zero. All 17 keys and values
    # still matter, but the other 16 queries have no path to the outputs.
    q, k, v = qkv.transpose(2, 0, 3, 1, 4)
    if last:
        q = q[:, :, :1]
        bias = bias[:, :1]
    logits = (q @ k.swapaxes(-1, -2)).astype(jnp.float32) * q.shape[-1] ** -0.5
    return (nn.softmax(logits + bias).astype(qkv.dtype) @ v).transpose(0, 2, 1, 3)


def forward(w, rows, variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown inference variant: {variant}")
    if "tile" not in w["stem"]:
        raise ValueError("expected a pure Transformer")
    tiles = rows[:, :16].astype("i")
    board = w["stem"]["tile"][tiles] + w["position"]
    ctx = jnp.concatenate(
        [nn.one_hot(rows[:, 16].astype("i"), 16), rows[:, 17:22]], axis=1
    )
    context = linear(ctx, w["context"])
    x = jnp.concatenate([context[:, None, :], board], axis=1)
    width = x.shape[-1]
    rel = jnp.asarray(offsets())
    for i, b in enumerate(w["blocks"]):
        last = i == len(w["blocks"]) - 1
        if i == 0 and variant != "global":
            projected = _first_qkv(w, tiles, context, b)
        else:
            projected = linear(normalize(x, b["ln"]), b["qkv"])
        dtype = b["qkv"][0].dtype
        qkv = projected.astype(dtype).reshape(-1, 17, 3, HEADS, width // HEADS)
        bias = b["bias"][:, rel]
        if variant == "all_fused" or (variant in ("fused", "fused_bf16") and not last):
            attended = _fused(qkv, bias, round_qk=variant != "fused")
        else:
            attended = _attention(qkv, bias, last and variant != "exact")
        if last:
            if variant in ("exact", "all_fused"):
                # Keep both attention matmuls at the reference shape. A
                # single query can select a differently rounded GPU kernel.
                attended = jax.lax.optimization_barrier(attended)[:, :1]
            x = x[:, :1]
        x = x + linear(attended.reshape(x.shape), b["out"])
        x = x + linear(nn.gelu(linear(normalize(x, b["ln2"]), b["up"])), b["down"])
    y = linear(normalize(x[:, 0], w["norm"]), w["head"])
    return jnp.where(rows[:, 22:26] > -1000, y[:, :4], -1e6), y[:, 4:]


def _fused(qkv, bias, *, round_qk=False):
    """One Triton program per board/head, with no global attention matrix."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n, tokens, _, heads, d = qkv.shape
    if d > 32 or qkv.dtype != jnp.bfloat16:
        raise ValueError("the fused kernel expects BF16 heads up to 32 channels")

    def kernel(qkv_ref, bias_ref, out_ref):
        # Pad only in registers so the two matrix products can use tensor cores.
        axis = jnp.arange(32)
        row, col = axis[:, None], axis[None, :]
        valid = (row < tokens) & (col < d)

        def load(i):
            return pl.load(qkv_ref, (row, i, col), mask=valid, other=0.0)

        q, k, v = load(0), load(1), load(2)
        b = pl.load(
            bias_ref, (row, col), mask=(row < tokens) & (col < tokens), other=0.0
        )
        # Backends differ on whether the reference materializes a BF16
        # intermediate here. Compare both choices before the FP32 softmax.
        dot = pl.dot(q, k.T)
        if round_qk:
            dot = dot.astype(q.dtype).astype(jnp.float32)
        logits = jnp.where(col < tokens, dot * d**-0.5 + b, -jnp.inf)
        exp = jnp.exp(logits - logits.max(axis=1, keepdims=True))
        p = (exp / exp.sum(axis=1, keepdims=True)).astype(v.dtype)
        result = pl.dot(p, v).astype(v.dtype)
        pl.store(out_ref, (row, col), result, mask=valid)

    return pl.pallas_call(
        kernel,
        grid=(n, heads),
        in_specs=[
            pl.BlockSpec((None, tokens, 3, None, d), lambda i, j: (i, 0, 0, j, 0)),
            pl.BlockSpec((None, tokens, tokens), lambda i, j: (j, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, tokens, None, d), lambda i, j: (i, 0, j, 0)),
        out_shape=jax.ShapeDtypeStruct((n, tokens, heads, d), qkv.dtype),
        compiler_params=plt.CompilerParams(num_warps=1),
        interpret=jax.default_backend() == "cpu",
        name="threes_attention",
    )(qkv, bias)
