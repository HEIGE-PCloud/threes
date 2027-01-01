import unittest

import jax
import numpy as np

from . import line_noise as noise
from . import line_noise_report as report
from . import rollout, search
from .test_line_gain import tiny


class NoiseTest(unittest.TestCase):
    def test_unbiased_square_and_kl_bracket(self):
        # Enumerate every equally likely triplet from two possible searches.
        q = np.array([[0.25, 0.75, 0, 0], [0.75, 0.25, 0, 0]])
        z = (np.arange(8)[None, :] >> np.arange(3)[:, None]) & 1
        p = q[z]
        model = np.tile([0.625, 0.375, 0, 0], (8, 1))
        values, _ = report.terms(p, z, {"test": model})
        self.assertAlmostEqual(values["squared_noise"].mean(), 0.125)
        self.assertAlmostEqual(values["test_squared_excess"].mean(), 2 * 0.125**2)
        self.assertAlmostEqual(values["different_move_percent"].mean(), 50)
        actual = report.kl(q, q.mean(0)).mean()
        self.assertLess(values["kl_empirical"].mean(), actual)
        self.assertGreater(values["kl_leave_one_out"].mean(), actual)
        np.testing.assert_allclose(
            values["test_kl"], values["kl_empirical"] + values["test_kl_to_average"]
        )

    def test_repeat_switch_excludes_own_search(self):
        a = np.array([[0, 0], [1, 0], [1, 0]])
        b = np.array([[1, 0], [0, 0], [0, 0]])
        diff = report.compare(a, b)
        np.testing.assert_array_equal(diff["nested_flip_percent"], [100, 0])
        np.testing.assert_allclose(diff["independent_flip_percent"], [100 / 3, 0])
        x, n = report.repeat_switch(a, b)["high_repeats_new_percent"]
        np.testing.assert_array_equal(n, [6, 0])
        np.testing.assert_array_equal(x, [200, 0])

    def test_deal_clusters(self):
        x = np.array([1.0, 3.0, 2.0])
        ids = np.arange(3)
        a = report.interval(x, ids)
        self.assertAlmostEqual(a[2] - 2, 1.96 / np.sqrt(3))
        np.testing.assert_allclose(report.interval(x.repeat(5), ids.repeat(5)), a)

    def test_shift_uses_off_diagonal_products(self):
        rng = np.random.default_rng(91)
        p, q = rng.dirichlet(np.ones(4), size=(2, 8, 10))
        signal, total = report.shift(p, q)
        changes = q - p
        products = np.einsum("ijk,ljk->ilj", changes, changes)
        np.testing.assert_allclose(signal, products[~np.eye(8, dtype=bool)].mean(0))
        np.testing.assert_allclose(total, products[np.eye(8, dtype=bool)].mean(0))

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
