import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import attention, learn, network


class ArchitectureTest(unittest.TestCase):
    def test_relative_offsets(self):
        r = attention.offsets()
        self.assertEqual(r.shape, (17, 17))
        self.assertEqual(len(np.unique(r)), 52)
        self.assertEqual(r[1, 2], r[6, 7])
        self.assertNotEqual(r[2, 1], r[1, 2])
        self.assertNotEqual(r[1, 5], r[1, 2])
        self.assertTrue((r[1:, 1:].diagonal() == 24).all())

    def test_models(self):
        row = jnp.array(
            [
                1,
                2,
                3,
                4,
                5,
                6,
                1,
                2,
                0,
                0,
                1,
                2,
                3,
                4,
                0,
                0,
                1,
                0.5,
                0.25,
                0,
                0,
                1,
                0,
                -1000,
                0,
                0,
                0.25,
                0,
                0.25,
                0.5,
                10,
                15,
                10000,
                300,
            ]
        )
        rows = row[learn.permutations()]
        with tempfile.TemporaryDirectory() as d:
            for name in trial.ARMS:
                with self.subTest(name=name):
                    w = trial.init(name, 17)
                    self.assertLess(
                        abs(sum(x.size for x in jax.tree.leaves(w)) / 134156 - 1), 0.01
                    )
                    path = Path(d) / (name + ".npz")
                    trial.save(path, w)
                    restored = trial.load(path, name)
                    for x, y in zip(
                        jax.tree.leaves(w), jax.tree.leaves(restored), strict=True
                    ):
                        np.testing.assert_array_equal(x, y)
                    p, v = network.predict(restored, rows)
                    self.assertEqual(p.shape, (8, 4))
                    self.assertTrue(np.isfinite(v).all())
                    np.testing.assert_array_equal(p == 0, rows[:, 22:26] < 0)
                    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
                    after, stats = learn.train(
                        w, (rows,), jax.random.key(0), 0.0004, 16, 16
                    )
                    self.assertTrue(np.isfinite(stats).all())
                    self.assertLess(
                        float(learn.loss(after, rows)), float(learn.loss(w, rows))
                    )
