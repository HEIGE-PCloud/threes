import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import budget, learn, network


class BudgetTest(unittest.TestCase):
    def test_blocks_preserve_optimizer_and_random_stream(self):
        rows = np.zeros((64, 34), dtype="f")
        rows[:, :16] = np.random.default_rng(0).integers(0, 9, size=(64, 16))
        rows[:, 26:30] = np.eye(4, dtype="f")[np.arange(64) % 4]
        rows[:, 30:] = [9, 90, 17000, 16201]
        rows = jnp.asarray(rows)
        w = network.initialize(55)
        z = jax.tree.map(jnp.zeros_like, w)
        key = jax.random.key(321)
        whole, expected = learn.train(w, (rows,), key, 0.0003, 16, 8, len(rows))
        state = (w, z, z)
        chunks = []
        for i in (0, 4):
            state, stats = budget.block(
                state,
                rows[:, :16].astype("uint8"),
                rows[:, 16:],
                key,
                0.0003,
                16,
                8,
                i,
                4,
            )
            chunks.append(stats)
        np.testing.assert_allclose(
            jnp.concatenate(chunks), expected, rtol=1e-5, atol=1e-6
        )
        for a, b in zip(whole, state[0]):
            np.testing.assert_allclose(a, b, atol=1e-6)
        terms = budget.evaluate(w, rows.reshape(4, 16, 34))
        np.testing.assert_allclose(
            terms[:, :, 0].mean(), learn.loss(w, rows), rtol=1e-6
        )
