"""The 67k score CNN, with the same NPZ layout and OHWI kernels as MLX."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, nn

SUPPORT = np.array([0] + [3 * 2**i for i in range(24)], dtype="f")
SHAPES = (
    [(32, 3, 3, 16), (32,), (21, 32)]
    + [(32, 3, 3, 32), (32,)] * 4
    + [(32, 8), (8,), (128, 128), (128,), (128, 62), (62,)]
)


def initialize(seed):
    rng = np.random.default_rng(seed)
    weights = []
    for shape in SHAPES:
        if len(shape) == 1:
            weights.append(np.zeros(shape, "f"))
        else:
            fan = np.prod(shape[1:]) if len(shape) == 4 else shape[0]
            std = 0.005 if shape[-1] == 62 else (2 / fan) ** 0.5
            weights.append(rng.normal(0, std, shape).astype("f"))
    k = np.arange(25, dtype="f")
    weights[-1][12:] = np.concatenate([-0.12 * (k - 6) ** 2, -0.12 * (k - 9) ** 2])
    return jax.device_put(tuple(weights))


def load(path):
    with np.load(path, allow_pickle=False) as f:
        if bool(f.get("final_score", False)) or sum(k.isdigit() for k in f) != len(
            SHAPES
        ):
            raise ValueError("expected a discounted score CNN")
        weights = tuple(f[str(i)].astype("f") for i in range(len(SHAPES)))
        gamma = float(f["discount"])
        if not 0 <= gamma <= 1 or any(
            w.shape != shape or not np.isfinite(w).all()
            for w, shape in zip(weights, SHAPES)
        ):
            raise ValueError("invalid score CNN checkpoint")
    return jax.device_put(weights), gamma


def save(path, weights, gamma):
    arrays = {str(i): w for i, w in enumerate(jax.device_get(weights))}
    if not all(np.isfinite(w).all() for w in arrays.values()):
        raise FloatingPointError("nonfinite model")
    tmp = Path(path).with_suffix(".tmp.npz")
    np.savez(tmp, **arrays, normalize=False, final_score=False, discount=gamma)
    tmp.replace(path)


def forward(w, x):
    encoded = nn.one_hot(x[:, :17].astype(jnp.int32), 16)
    context = jnp.concatenate([encoded[:, 16], x[:, 17:22]], axis=1)

    def conv(i, h):
        return (
            lax.conv_general_dilated(
                h, w[i], (1, 1), "SAME", dimension_numbers=("NHWC", "OHWI", "NHWC")
            )
            + w[i + 1]
        )

    def activate(h):
        z = h - h.mean(-1, keepdims=True)
        return nn.relu(z * lax.rsqrt((z * z).mean(-1, keepdims=True) + 1e-5))

    h = (
        conv(0, encoded[:, :16].reshape(-1, 4, 4, 16))
        + (context @ w[2])[:, None, None, :]
    )
    for i in (3, 7):
        h += conv(i + 2, activate(conv(i, activate(h))))
    cells = activate(h) @ w[11] + w[12]
    hidden = activate(cells.reshape(-1, 128) @ w[13] + w[14])
    y = hidden @ w[15] + w[16]
    return jnp.where(x[:, 22:26] > -1000, y[:, :4], -1e6), y[:, 4:]


def predict(weights, obs):
    logits, y = forward(weights, obs)
    return nn.softmax(logits), nn.softmax(y[:, 8:33]) @ jnp.asarray(SUPPORT)
