import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import attention
from . import fast_inference as fast


class FastInferenceTest(unittest.TestCase):
    def test_forward(self):
        rng = np.random.default_rng(830)
        w = attention.initialize(890, "transformer-268k")
        # Initialization zeros all relative biases. Exercise the signed
        # offsets, the special global-token entries and the QKV bias too.
        for b in w["blocks"]:
            b["bias"] = jnp.asarray(rng.standard_normal((4, 52)), jnp.float32)
            k, v = b["qkv"]
            b["qkv"] = k, jnp.asarray(rng.normal(0, 0.1, v.shape), jnp.float32)
        rows = rng.random((16, 34), dtype=np.float32)
        # Include every tile at every square and every legal-action mask.
        rows[:, :16] = (np.arange(16)[:, None] + np.arange(16)) % 16
        rows[:, 16] = np.arange(16)
        rows[:, 22:26] = -1000 * ((np.arange(16)[:, None] >> np.arange(4)) & 1)
        reference = jax.jit(attention.forward)
        candidate = jax.jit(fast.forward, static_argnums=2)
        for mixed in (False, True):
            weights = attention.mixed(w) if mixed else w
            target = reference(weights, rows)
            for variant in fast.VARIANTS:
                if not mixed and variant in ("fused", "fused_bf16", "all_fused"):
                    continue
                with self.subTest(variant=variant, mixed=mixed):
                    pred = candidate(weights, rows, variant)
                    np.testing.assert_array_equal(pred[0] == -1e6, rows[:, 22:26] < 0)
                    for result, expected in zip(pred, target, strict=True):
                        self.assertTrue(np.isfinite(result).all())
                        # BF16 dot and softmax rounding can vary across kernels.
                        np.testing.assert_allclose(
                            result, expected, atol=0.005 if mixed else 2e-5
                        )

    def test_fused_masks_padding_and_routes_heads(self):
        # With zero queries and keys, one-hot bias picks a known value for
        # every query. This exercises token 16 and channel 23 near padding.
        heads = np.arange(4)
        query = np.arange(17)
        keys = (heads[:, None] * 3 + query) % 17
        bias = jnp.where(jnp.arange(17) == keys[:, :, None], 0.0, -100.0)
        values = jnp.arange(2 * 17 * 4 * 24).reshape(2, 17, 4, 24) % 127
        qkv = jnp.zeros((2, 17, 3, 4, 24), jnp.bfloat16)
        qkv = qkv.at[:, :, 2].set(values.astype(jnp.bfloat16))
        out = jax.jit(fast._fused)(qkv, bias)
        expected = np.asarray(values)[:, keys.T, heads, :]
        np.testing.assert_array_equal(out.astype(jnp.float32), expected)

    def test_bad_configuration(self):
        w = attention.initialize(0, "transformer-268k")
        rows = jnp.zeros((2, 26))
        with self.assertRaisesRegex(ValueError, "unknown inference"):
            fast.forward(w, rows, "other")
        with self.assertRaisesRegex(ValueError, "BF16"):
            fast.forward(w, rows, "fused")
