import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import learn, line_model


def examples():
    rows = np.zeros((3, 34), dtype="f")
    rows[:, :16] = np.random.default_rng(32).integers(0, 14, (3, 16))
    rows[:, 16:22] = [2, 0.5, 0.25, 0.75, 0, 1]
    rows[1, 23] = -1000
    rows[2, 22:26] = -1000
    return rows


class LineModelTest(unittest.TestCase):
    def test_size_and_mixed_precision(self):
        w = line_model.initialize(0)
        self.assertEqual(sum(v.size for v in jax.tree.leaves(w)), 268251)
        mixed = line_model.mixed(w)
        self.assertEqual(mixed["blocks"][0]["read"][0].dtype, jnp.bfloat16)
        self.assertEqual(mixed["blocks"][0]["read"][1].dtype, jnp.float32)
        self.assertEqual(mixed["lines"].dtype, jnp.float32)
        self.assertTrue(all(t.dtype == jnp.float32 for t in jax.tree.leaves(w)))

    def test_symmetries_and_legal_moves(self):
        w = line_model.initialize(11)
        perms = learn.permutations()
        rows = examples()[:, perms].reshape(-1, 34)
        evaluate = jax.jit(line_model.forward)
        for net in (w, line_model.mixed(w)):
            logits, values = evaluate(net, rows)
            np.testing.assert_array_equal(logits == -1e6, rows[:, 22:26] < 0)
            logits = np.asarray(logits).reshape(3, 8, 4)
            values = np.asarray(values).reshape(3, 8, 58)
            self.assertGreater(np.ptp(logits[0, 0]), 1e-4)
            expected = logits[:, 0, perms[:, 22:26] - 22]
            np.testing.assert_allclose(logits, expected, atol=2e-6)
            invariant = np.broadcast_to(values[:, :1], values.shape)
            np.testing.assert_allclose(values, invariant, atol=2e-6)

    def test_gradients(self):
        w = line_model.initialize(23)
        rows = jnp.asarray(examples()[:2, :26])

        def loss(weights):
            logits, values = line_model.forward(line_model.mixed(weights), rows)
            return -jax.nn.log_softmax(logits)[:, 0].mean() + (values**2).mean()

        before, grad = jax.jit(jax.value_and_grad(loss))(w)
        self.assertTrue(all(np.isfinite(v).all() for v in jax.tree.leaves(grad)))
        for b in grad["blocks"]:
            for key in ("read", "write", "up", "down"):
                self.assertGreater(np.linalg.norm(b[key][0]), 0)
        for key in ("context", "value", "policy"):
            self.assertGreater(np.linalg.norm(grad[key][0]), 0)
        self.assertGreater(np.linalg.norm(grad["lines"]), 0)
        after = jax.tree.map(lambda v, g: v - 0.001 * g, w, grad)
        self.assertLess(float(jax.jit(loss)(after)), float(before))
