"""Discounted score CNNs with OHWI kernels. The 67k model matches MLX."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, nn

from . import game

SUPPORT = np.array([0] + [3 * 2**i for i in range(24)], dtype="f")
# Channels, residual blocks, cell projection, hidden units.
ARCHITECTURES = {
    "cnn": (32, 2, 8, 128),
    "cnn-134k": (36, 3, 14, 200),
    "cnn-268k": (56, 3, 19, 240),
    "cnn-1m": (128, 3, 16, 256),
}


def shapes(architecture):
    c, blocks, projection, hidden = ARCHITECTURES[architecture]
    return (
        [(c, 3, 3, 16), (c,), (21, c)]
        + [(c, 3, 3, c), (c,)] * (2 * blocks)
        + [
            (c, projection),
            (projection,),
            (16 * projection, hidden),
            (hidden,),
            (hidden, 62),
            (62,),
        ]
    )


def architecture_of(weights):
    layout = [w.shape for w in weights]
    for name in ARCHITECTURES:
        if layout == shapes(name):
            return name
    raise ValueError("unsupported score CNN checkpoint")


def initialize(seed, architecture="cnn"):
    rng = np.random.default_rng(seed)
    weights = []
    for shape in shapes(architecture):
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
        count = sum(k.isdigit() for k in f)
        if bool(f.get("final_score", False)) or count not in {
            len(shapes(a)) for a in ARCHITECTURES
        }:
            raise ValueError("expected a discounted score CNN")
        weights = tuple(f[str(i)].astype("f") for i in range(count))
        architecture_of(weights)
        gamma = float(f["discount"])
        if not 0 <= gamma <= 1 or any(not np.isfinite(w).all() for w in weights):
            raise ValueError("invalid score CNN checkpoint")
    return jax.device_put(weights), gamma


def save(path, weights, gamma):
    arrays = {str(i): w for i, w in enumerate(jax.device_get(weights))}
    if not all(np.isfinite(w).all() for w in arrays.values()):
        raise FloatingPointError("nonfinite model")
    tmp = Path(path).with_suffix(".tmp.npz")
    np.savez(tmp, **arrays, normalize=False, final_score=False, discount=gamma)
    tmp.replace(path)


@partial(
    jax.tree_util.register_dataclass, data_fields=["weights"], meta_fields=["variant"]
)
@dataclass(frozen=True)
class Inference:
    """Opt-in, static implementation choice. Never saved in a checkpoint."""

    weights: dict
    variant: str


def forward(w, x):
    if isinstance(w, Inference):
        from . import fast_inference

        return fast_inference.forward(w.weights, x, w.variant)
    if isinstance(w, dict) and "blocks" in w:
        from . import attention

        return attention.forward(w, x)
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
    for i in range(3, len(w) - 6, 4):
        h += conv(i + 2, activate(conv(i, activate(h))))
    cells = activate(h) @ w[-6] + w[-5]
    hidden = activate(cells.reshape(x.shape[0], -1) @ w[-4] + w[-3])
    y = hidden @ w[-2] + w[-1]
    return jnp.where(x[:, 22:26] > -1000, y[:, :4], -1e6), y[:, 4:]


class SplitPrediction(NamedTuple):
    """Use two frozen models in a search ablation, one per output."""

    policy: dict
    value: dict


def discounted_gain(weights):
    return isinstance(weights, dict) and "lines" in weights and "gain" in weights


def scalar_score(weights):
    """Static check for the five-output Swipe-Line architecture."""
    return (
        isinstance(weights, dict)
        and "lines" in weights
        and ("gain" in weights or weights["value"][1].shape == (1,))
    )


def final_score(weights):
    return scalar_score(weights) and not discounted_gain(weights)


def discount(weights):
    return 1.0 if final_score(weights) else game.GAIN_DISCOUNT


def predict(weights, obs):
    if isinstance(weights, SplitPrediction):
        p, _ = predict(weights.policy, obs)
        _, v = predict(weights.value, obs)
        return p, v
    logits, y = forward(weights, obs)
    if discounted_gain(weights):
        # Train on the unconstrained scalar, but back up nonnegative points.
        return nn.softmax(logits), jnp.maximum(0.0, y[:, 0]) * game.gain_scale(obs)
    if scalar_score(weights):
        return nn.softmax(logits), y[:, 0]
    return nn.softmax(logits), nn.softmax(y[:, 8:33]) @ jnp.asarray(SUPPORT)
