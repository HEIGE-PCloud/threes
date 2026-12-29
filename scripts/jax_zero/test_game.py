import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import game, network


class GameTest(unittest.TestCase):
    def test_opening(self):
        s = jax.jit(jax.vmap(game.opening))(jax.random.split(jax.random.key(2), 32))
        np.testing.assert_equal(np.count_nonzero(s.board, axis=1), np.full(32, 9))
        all_seen = jnp.column_stack([s.board, s.hint])
        for rank in (1, 2, 3):
            np.testing.assert_array_equal(
                (all_seen == rank).sum(1) + s.ordinary[:, rank - 1], 4
            )

    def test_swipe(self):
        board = jnp.array([1, 2, 1, 2, 3, 3, 3, 3, 0, 0, 3, 4, 1, 1, 0, 0])
        after, lines = game.swipe(board, 2)
        np.testing.assert_array_equal(
            after, [3, 1, 2, 0, 4, 3, 3, 0, 0, 3, 4, 0, 1, 1, 0, 0]
        )
        np.testing.assert_array_equal(lines, [True, True, True, False])
        self.assertEqual(game.score(after), 30)
        self.assertTrue(game.terminal(jnp.ones(16, dtype=int)))
        self.assertFalse(game.terminal(board))

    def test_bonus_cycle_and_reshuffle(self):
        s = game.opening(jax.random.key(7))._replace(
            moves=20, ordinary=jnp.array([1, 0, 0])
        )
        board = s.board.at[0].set(11)
        first = game.draw(s, board, jnp.zeros(3))
        self.assertEqual(first.hint, 1)
        np.testing.assert_array_equal(first.ordinary, 4)
        self.assertEqual(first.slots, 21)
        for i in range(3):
            bonus = game.draw(first, board, jnp.array([0.0, (i + 0.5) / 3, 0.0]))
            self.assertEqual(bonus.hint, 8 - i)
            self.assertEqual(bonus.slots, 0)
            np.testing.assert_array_equal(bonus.ordinary, 4)
            self.assertEqual(game.draw(bonus, board, jnp.zeros(3)).hint, 1)
        self.assertEqual(game.draw(first, s.board, jnp.zeros(3)).slots, 21)
        self.assertEqual(game.draw(first, board, jnp.ones(3) * 0.9).slots, 20)
        last = game.draw(first._replace(moves=41, slots=1), board, jnp.ones(3) * 0.9)
        self.assertEqual(last.hint, 6)
        self.assertEqual(last.slots, 21)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            w = network.initialize(0)
            self.assertEqual(sum(a.size for a in w), 67078)
            network.save(path, w, 0.98)
            loaded, gamma = network.load(path)
            self.assertEqual(gamma, 0.98)
            for a, b in zip(w, loaded):
                np.testing.assert_array_equal(a, b)

    def test_wide_checkpoint_and_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            weights = network.initialize(5, "cnn-1m")
            self.assertEqual(sum(w.size for w in weights), 990542)
            network.save(path, weights, 0.98)
            loaded, gamma = network.load(path)
            self.assertEqual(network.architecture_of(loaded), "cnn-1m")
            self.assertEqual(gamma, 0.98)
            obs = jnp.zeros((2, 26)).at[:, 22].set(-1000)
            policy, value = jax.jit(network.predict)(loaded, obs)
            self.assertEqual(policy.shape, (2, 4))
            np.testing.assert_array_equal(policy[:, 0], 0)
            np.testing.assert_allclose(policy.sum(1), 1, atol=1e-6)
            self.assertTrue(jnp.isfinite(value).all())
            with self.assertRaises(ValueError):
                network.architecture_of(loaded[:-4])
