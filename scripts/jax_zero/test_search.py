import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from . import game, network, search


class SearchTest(unittest.TestCase):
    def test_puct_and_ties(self):
        node = search.Evaluation(jnp.array([0.0, 0.8, 0.1, 0.1]), 0.0, 0.0, -1)
        visits = jnp.array([0, 1, 0, 0])
        total = jnp.array([0.0, 500.0, 0.0, 0.0])
        self.assertEqual(search.select(node, visits, total, True), 3)
        self.assertEqual(search.select(node, visits, total, False), 1)

    def test_backup_different_depths(self):
        # Lane 0: root action 2 -> node 1 action 1 -> leaf.
        # Lane 1: root action 3 -> loss. Padding must not count as visits.
        tree = search.Tree(
            None,
            jnp.array([[-1, 2 * 144], [-1, -1]]),
            jnp.array([[0.0, 8.0], [0.0, 0.0]]),
            jnp.zeros((2, 2, 4), int),
            jnp.zeros((2, 2, 4)),
        )
        result = search.backup(
            tree,
            jnp.array([5 * 144, 3 * 144]),
            jnp.array([4.0, 7.0]),
            jnp.array([20.0, 0.0]),
            0.5,
        )
        np.testing.assert_array_equal(result.visits.sum((1, 2)), [2, 1])
        np.testing.assert_array_equal(result.total[:, 0], [[0, 0, 15, 0], [0, 0, 0, 7]])
        self.assertEqual(result.total[0, 1, 1], 14.0)

    def test_chance_reuse(self):
        state = game.opening(random.key(2))
        nodes = search.Evaluation(
            jnp.ones((2, 4)) * 0.25, jnp.ones(2), jnp.zeros(2), jnp.full(2, -1)
        )
        tree = search.Tree(
            nodes,
            jnp.full(2, -1),
            jnp.zeros(2),
            jnp.zeros((2, 4), int),
            jnp.zeros((2, 4)),
        )
        run = jax.jit(search.descend)
        first, tag, _, _ = run(tree, state, random.key(0))
        tree = tree._replace(tag=tree.tag.at[1].set(tag))
        again, tag2, _, _ = run(tree, state, random.key(0))
        self.assertEqual(first.moves, 1)
        self.assertEqual(again.moves, 2)
        self.assertEqual(tag2 // (4 * 144), 1)
        outcomes = jax.vmap(search.descend, in_axes=(None, None, 0))(
            tree, state, random.split(random.key(3), 64)
        )
        self.assertEqual(set(map(int, outcomes[0].moves)), {1, 2})

    def test_compiled_search(self):
        keys = random.split(random.key(42), 8)
        states = jax.vmap(game.opening)(keys)
        # Only Left wins immediately. Right first shifts the pair into the gap.
        win = jnp.array([14, 14, 0, 0] + [0] * 12)
        states = states._replace(board=states.board.at[0].set(win))
        weights = network.initialize(3)
        run = jax.jit(lambda s, k: search.search(weights, s, k, 16, explore=True))
        out = run(states, keys)
        np.testing.assert_array_equal(out.visits.sum(1), 16)
        np.testing.assert_array_equal(out.policy[0], [0, 0, 1, 0])
        self.assertEqual(out.action[0], 2)
        self.assertEqual(out.total[0, 2], 16 * 3**12)
        legal = out.observation[:, 22:26] == 0
        np.testing.assert_array_equal(out.visits[1:] > 0, legal[1:])
        np.testing.assert_allclose(out.policy.sum(1), 1.0)
        self.assertTrue(jnp.isfinite(out.total).all())
        rev = run(jax.tree.map(lambda x: x[::-1], states), keys[::-1])
        np.testing.assert_array_equal(rev.visits, out.visits[::-1])
