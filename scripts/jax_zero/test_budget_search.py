import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from . import budget_search, game, search


def predict(_, rows):
    # Deterministic, independent of GEMM rounding and compacted batch size.
    prior = jnp.broadcast_to(jnp.array([0.125, 0.25, 0.5, 0.125]), (len(rows), 4))
    value = rows[:, :16].sum(1) * 8 + rows[:, 16]
    return prior, value


class BudgetSearchTest(unittest.TestCase):
    def test_priority(self):
        keys = random.split(random.key(22), 4)
        votes = jnp.array([[8, 0, 0, 0], [2, 3, 1, 2], [0, 4, 0, 4], [0, 6, 1, 1]])
        adaptive = budget_search.selected(votes, keys, 2, "adaptive")
        np.testing.assert_array_equal(adaptive, [2, 1])
        # Random selection is independent of the visits and keyed by position.
        rand = budget_search.selected(votes, keys, 2, "random")
        reverse = budget_search.selected(votes, keys[::-1], 2, "random")
        np.testing.assert_array_equal(rand, 3 - reverse)

    def test_invalid_budgets(self):
        for budgets in ((), (0, 8), (8, 8), (16, 4)):
            with self.assertRaises(ValueError):
                budget_search.snapshots(None, None, None, budgets)
        states = game.State(jnp.zeros((4, 16)), None, None, None, None)
        for kwargs in ({"keep": 5}, {"mode": "unknown"}, {"fast": 0}, {"full": 64}):
            with self.assertRaises(ValueError):
                budget_search.capped(None, states, None, **kwargs)

    def test_protect_endgame(self):
        keys = random.split(random.key(91), 4)
        votes = jnp.array(
            [[64, 0, 0, 0], [63, 1, 0, 0], [32, 32, 0, 0], [36, 28, 0, 0]]
        )
        boards = jnp.array([[14], [14], [13], [14]])
        for keep, expected in ((1, [3]), (2, [3, 1]), (3, [3, 1, 2])):
            ids = budget_search.selected(votes, keys, keep, "endgame", boards)
            np.testing.assert_array_equal(ids, expected)

    @patch.object(search.network, "predict", predict)
    def test_prefix_and_continuation(self):
        keys = random.split(random.key(22), 8)
        states = jax.vmap(game.opening)(keys)
        win = jnp.array([14, 14] + [0] * 14)
        states = states._replace(board=states.board.at[0].set(win))
        caps = (4, 8, 16)

        def run(s, k, mode, explore):
            prefix = budget_search.snapshots(None, s, k, caps, explore=explore)
            mixed, mask = budget_search.capped(
                None, s, k, 8, 16, mode=mode, explore=explore
            )
            refs = tuple(search.search(None, s, k, n, 0.995, explore) for n in caps)
            return prefix, mixed, mask, refs

        compiled = jax.jit(run, static_argnames=("mode", "explore"))
        for mode, explore in (
            ("random", False),
            ("adaptive", True),
            ("endgame", False),
        ):
            with self.subTest(mode=mode):
                results, mixed, mask, refs = compiled(states, keys, mode, explore)
                self.assertEqual(int(mask.sum()), 2)
                self.assertEqual(int(mixed.action[0]), 2)
                np.testing.assert_array_equal(
                    mixed.visits.sum(1), np.where(mask, 16, 8)
                )
                for out, ref in zip(results, refs):
                    for a, b in zip(out, ref):
                        np.testing.assert_allclose(a, b, rtol=1e-6)
                for x, fast, full in zip(mixed, refs[1], refs[2]):
                    np.testing.assert_allclose(x[mask], full[mask], rtol=1e-6)
                    np.testing.assert_allclose(x[~mask], fast[~mask], rtol=1e-6)

    @patch.object(search.network, "predict", predict)
    def test_compacted_work(self):
        keys = random.split(random.key(22), 8)
        states = jax.vmap(game.opening)(keys)
        with patch.object(search, "grow", wraps=search.grow) as grow:
            jax.eval_shape(budget_search.capped, None, states, keys)
            # Every lane runs 64 steps. Only two run steps 65..256.
            work = [(len(c.args[2]), c.args[4], c.args[5]) for c in grow.call_args_list]
            self.assertEqual(work, [(8, 0, 64), (2, 64, 256)])
