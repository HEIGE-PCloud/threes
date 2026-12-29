import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import game, learn, network


class LearnTest(unittest.TestCase):
    def test_score_distribution(self):
        points = jnp.array(
            [0.0, 1.0, 3.0, 7.0, 54321.0, 1000000.0, network.SUPPORT[-1]]
        )
        targets = learn.score_targets(points)
        np.testing.assert_allclose(targets.sum(1), 1)
        np.testing.assert_allclose(targets @ network.SUPPORT, points, rtol=1e-6)

    def test_learn_and_transforms(self):
        s = game.opening(jax.random.key(45))
        legal, _, _ = game.actions(s.board)
        obs = game.observation(s, legal)
        row = jnp.concatenate(
            [obs, legal / legal.sum(), jnp.array([9.0, 100.0, 2500.0, 800.0])]
        )
        rows = row[learn.permutations()]
        moves = jax.vmap(game.actions)(rows[:, :16].astype(int))[0]
        np.testing.assert_array_equal(moves, rows[:, 22:26] == 0.0)
        np.testing.assert_array_equal(moves, rows[:, 26:30] > 0.0)
        w = network.initialize(5)
        after, stats = learn.train(w, (rows,), jax.random.key(1), 0.0004, 16, 12)
        self.assertTrue(jnp.isfinite(stats).all())
        self.assertLess(learn.loss(after, rows), learn.loss(w, rows))
