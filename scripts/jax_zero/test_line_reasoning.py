import itertools
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import learn, line_model, line_online
from . import line_reasoning as models
from . import line_teachers as teachers
from .test_line_model import examples


class ReasoningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = line_model.initialize(23, **line_online.v8_settings("test")["model"])
        cls.x = jnp.asarray(examples()[:2]).at[:, 26].set(1.0)

    def test_policy_preserving_and_budget(self):
        expected = line_model.forward(self.base, self.x)[0]
        for name in models.STUDENTS:
            w = models.initialize(self.base, name, 401)
            self.assertLessEqual(sum(v.size for v in jax.tree.leaves(w)), 1025570)
            np.testing.assert_allclose(
                line_model.forward(w, self.x)[0], expected, atol=1e-6
            )
            for mode in [line_model.mixed(w), w]:
                logits, value = line_model.forward(mode, self.x)
                self.assertTrue(np.isfinite(logits).all())
                np.testing.assert_array_equal(value, 0)

    def activate(self, name):
        w = models.initialize(self.base, name, 402)
        k, b = w[name]["out"]
        w[name]["out"] = jax.random.normal(jax.random.key(91), k.shape) * 0.1, b
        return w

    def test_active_equivariance_and_legality(self):
        perms = learn.permutations()
        rows = self.x[:, perms].reshape(-1, 34)
        for name in models.STUDENTS[1:]:
            w = self.activate(name)
            logits = np.asarray(line_model.forward(w, rows)[0]).reshape(2, 8, 4)
            expected = logits[:, 0, perms[:, 22:26] - 22]
            np.testing.assert_allclose(logits, expected, atol=4e-6)
            self.assertGreater(
                np.max(np.abs(logits[:, 0] - line_model.forward(self.base, self.x)[0])),
                1e-6,
            )
            np.testing.assert_array_equal(
                logits.reshape(-1, 4) == -1e6, rows[:, 22:26] < 0
            )

    def test_gradient_reaches_the_computation(self):
        for name, keys in [
            ("action", ("edge", "condition")),
            ("latent", ("prior", "dynamics", "project")),
            ("recurrent", ("input", "gate")),
        ]:

            def loss(w):
                return learn.outcome_loss(line_model.mixed(w), self.x, "policy")

            g = jax.jit(jax.grad(loss))(self.activate(name))
            for key in (*keys, "out"):
                self.assertGreater(np.linalg.norm(g[name][key][0]), 0, (name, key))
            self.assertTrue(all(np.isfinite(v).all() for v in jax.tree.leaves(g)))

    def test_soft_backup_and_depth(self):
        q = jnp.array([[1.0, 3.0, 1.0, 2.0]])
        np.testing.assert_allclose(models.backup(q, -q), [1.75])
        w = self.activate("latent")
        x = line_model.direction_features(w, self.x)
        outputs = [
            np.asarray(models.latent_scores(x, w["latent"], d)) for d in [1, 2, 3]
        ]
        for a, b in itertools.pairwise(outputs):
            self.assertGreater(np.max(np.abs(a - b)), 0.01)

    def test_halving_soft_labels_vs_visit_targets(self):
        rows = np.asarray(self.x)
        q = np.array([[0.33, 0, 0.67, 0], [0.542, 0, 0.458, 0]])
        teachers.validate(rows, q, np.array([2, 0]), "halving")
        with self.assertRaises(AssertionError):
            teachers.validate(rows, q, np.array([2, 0]), "scaled")
        with self.assertRaises(ValueError):
            teachers.validate(rows, np.roll(q, 1, axis=1), np.array([3, 1]), "halving")
        with self.assertRaises(AssertionError):
            teachers.validate(rows, q, np.array([0, 0]), "halving")
