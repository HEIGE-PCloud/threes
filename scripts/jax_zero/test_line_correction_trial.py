import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import learn, line_model
from . import line_correction_trial as trial
from .test_line_model import examples


class CorrectionTest(unittest.TestCase):
    def test_initialize_and_gradients(self):
        w = line_model.initialize(51)
        x = jnp.asarray(examples()[:2, :26])

        def policy(w):
            return line_model.forward(line_model.mixed(w), x)[0]

        base = policy(w)
        for arm in trial.ARMS:
            net = trial.variant(w, arm)
            np.testing.assert_allclose(policy(net), base, atol=1e-6)
        for arm, leaf in [("attention", "pool_query"), ("recurrent", "repeat_gate")]:
            model = trial.variant(w, arm)
            grad = jax.grad(lambda m: policy(m)[:, 0].sum())(model)
            self.assertGreater(float(jnp.linalg.norm(grad[leaf])), 0)
            model[leaf] = jnp.linspace(-0.3, 0.3, len(model[leaf]))
            batch = examples()[:, learn.permutations()].reshape(-1, 34)
            logits, v = line_model.forward(line_model.mixed(model), jnp.asarray(batch))
            logits = np.asarray(logits).reshape(-1, 8, 4)
            v = np.asarray(v).reshape(-1, 8, 58)
            np.testing.assert_allclose(
                logits, logits[:, 0, learn.permutations()[:, 22:26] - 22], atol=3e-6
            )
            np.testing.assert_allclose(v, np.broadcast_to(v[:, :1], v.shape), atol=3e-6)

    def test_compare(self):
        prior = np.array([[0.75, 0.25, 0, 0], [0.5, 0.5, 0, 0]])
        new = np.array([[0.04, 0.96, 0, 0], [0.55, 0.45, 0, 0]])
        stats = trial.compare(prior, new, new)
        self.assertEqual(stats["agreement"], 1)
        self.assertEqual(stats["high_margin"], 1)
        self.assertEqual(stats["high_margin_probability"], 0.96)
        self.assertEqual(stats["kl"], 0)
        self.assertEqual(stats["changed"], 1)
