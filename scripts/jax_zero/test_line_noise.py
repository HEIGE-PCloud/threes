import unittest

import jax
import numpy as np

from . import line_noise as noise
from . import rollout, search
from .test_line_gain import tiny


class NoiseTest(unittest.TestCase):
    def test_nested_matches_standalone(self):
        net = tiny()
        stream = rollout.start(np.uint32(120010000), 6)
        keys = noise.keys_for(noise.SEED, stream.ids, stream.states.moves)
        budgets = (8, 16, 32)
        obs, counts, moves = jax.device_get(
            noise.nested(net, stream.states, keys, budgets)
        )
        noise.validate(counts, moves, obs, budgets)
        for i, n in enumerate(budgets):
            r = jax.jit(search.search, static_argnames=("simulations", "explore"))(
                net, stream.states, keys, n, explore=False
            )
            np.testing.assert_array_equal(r.policy * n, counts[:, i])
            np.testing.assert_array_equal(r.action, moves[:, i])
            np.testing.assert_array_equal(r.observation, obs)

    def test_replicates_distinct_and_order_independent(self):
        ids, turns = np.array([8, 8, 9, 9], "u4"), np.array([2, 3, 2, 3], "i")

        def keys(seed, ids, turns):
            return np.asarray(jax.random.key_data(noise.keys_for(seed, ids, turns)))

        k = keys(9, ids, turns)
        self.assertEqual(
            len(np.unique(np.concatenate([k, keys(10, ids, turns)]), axis=0)), 8
        )
        np.testing.assert_array_equal(k[::-1], keys(9, ids[::-1], turns[::-1]))

    def test_invalid_counts(self):
        rows = np.zeros((1, 26))
        moves = np.zeros((1, 2), "u1")
        counts = np.array([[[3, 1, 0, 0], [4, 4, 0, 0]]], "u2")
        noise.validate(counts, moves, rows, (4, 8))
        with self.assertRaises(ValueError):
            noise.validate(counts, 1 - moves, rows, (4, 8))
        rows[:, 23] = -1e6
        with self.assertRaises(ValueError):
            noise.validate(counts, moves, rows, (4, 8))
        counts[0, 1] = [2, 6, 0, 0]
        with self.assertRaises(ValueError):
            noise.validate(counts, moves, np.zeros_like(rows), (4, 8))
