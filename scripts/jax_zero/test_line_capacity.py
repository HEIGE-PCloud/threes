import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import learn, line_model, line_online
from . import line_capacity as cap
from .line_capacity_confirm import select
from .line_capacity_probe import ablate, interval
from .test_line_model import examples


class CapacityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = line_model.initialize(42, **line_online.v8_settings("test")["model"])
        cls.x = jnp.asarray(examples()[:2])

    def test_initial_prediction_and_budget(self):
        original = line_model.forward(self.base, self.x)[0]
        for name in cap.ARMS:
            w = cap.expand(self.base, name)
            n = sum(v.size for v in jax.tree.leaves(w))
            target = int(name[0]) * 1000000 if name.endswith("m") else 1000000
            self.assertLess(abs(n / target - 1), 0.03)
            if target == 1000000:
                self.assertLessEqual(n, 1025570)
            logits, value = line_model.forward(w, self.x)
            np.testing.assert_allclose(logits, original, atol=1e-6)
            np.testing.assert_array_equal(value, 0)
        self.assertIn("value_hidden", self.base)

    def test_geometry(self):
        rel = cap.offsets()
        self.assertEqual(len(np.unique(rel)), 10)
        for p in learn.permutations()[:, :16]:
            np.testing.assert_array_equal(rel[np.ix_(p, p)], rel)

    def test_fixed_budget_selection(self):
        scores = {
            "base": 1,
            "head": 2,
            "attention": 3,
            "hybrid": 4,
            "lanes": 5,
            "8m": 6,
        }
        self.assertEqual(
            select({k: {"games": {"mean_score": v}} for k, v in scores.items()}),
            "lanes",
        )

    def test_clustered_interval(self):
        values = np.array([1.0, 2.0, 4.0])
        ids = np.arange(3)
        mean, lo, hi = interval(values, ids, 1.96)
        half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
        np.testing.assert_allclose(
            [mean, lo, hi], [values.mean(), mean - half, mean + half]
        )
        # Duplicating observations within each game adds no independent evidence.
        repeated = interval(values.repeat(4), ids.repeat(4), 1.96)
        np.testing.assert_allclose(repeated, [mean, lo, hi])
        with self.assertRaises(ValueError):
            interval(values, np.zeros(3), 1.96)

    def test_active_branches_and_symmetries(self):
        # Exercise nonzero outputs so a disconnected or asymmetric branch fails.
        perms = learn.permutations()
        rows = self.x[:, perms].reshape(-1, 34)
        rng = np.random.default_rng(7)
        for name in ("attention", "lanes", "hybrid"):
            w = cap.expand(self.base, name)
            original = line_model.forward(w, self.x)[0]
            layers = [b["attention"] for b in w["blocks"] if "attention" in b]
            if name == "lanes":
                layers.append(w["lane_policy"])
            for b in layers:
                k, d = b["out"]
                b["out"] = (jnp.asarray(rng.normal(0, 0.1, k.shape), "f"), d)
                if "relative" in b:
                    b["relative"] = jnp.asarray(rng.normal(size=(10, 4)), "f")
            logits = np.asarray(line_model.forward(w, rows)[0]).reshape(2, 8, 4)
            self.assertGreater(np.max(np.abs(logits[:, 0] - original)), 1e-6)
            np.testing.assert_allclose(
                line_model.forward(ablate(w), self.x)[0], original, atol=1e-6
            )
            np.testing.assert_allclose(
                logits, logits[:, 0, perms[:, 22:26] - 22], atol=2e-6
            )
            np.testing.assert_array_equal(
                logits.reshape(-1, 4) == -1e6, rows[:, 22:26] < 0
            )

    def test_cut_only_new_channels(self):
        w = cap.expand(self.base, "2m")
        for key, keep in (("down", 192), ("write", 352)):
            layer = w["blocks"][0]
            k, bias = layer[key]
            layer[key] = k.at[keep:].set(0.1), bias
        k, bias = w["policy"]
        w["policy"] = k.at[64:].set(0.1), bias
        reduced = ablate(w)
        self.assertGreater(float(w["policy"][0][-1, 0]), 0)
        np.testing.assert_allclose(
            line_model.forward(reduced, self.x)[0],
            line_model.forward(self.base, self.x)[0],
            atol=1e-6,
        )

    def test_gradients(self):
        w = cap.expand(self.base, "hybrid")
        rows = self.x.at[:, 26].set(1.0)

        def loss(v):
            return learn.outcome_loss(line_model.mixed(v), rows, "policy")

        g = jax.jit(jax.grad(loss))(w)
        for kernel in (g["blocks"][3]["attention"]["out"][0], g["policy"][0][64:]):
            self.assertGreater(np.linalg.norm(kernel), 0)
        self.assertTrue(all(np.isfinite(v).all() for v in jax.tree.leaves(g)))
