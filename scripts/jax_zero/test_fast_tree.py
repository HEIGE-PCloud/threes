import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from . import fast_tree, game, network, search


class FastTreeTest(unittest.TestCase):
    def test_all_packed_lines(self):
        codes = np.arange(65536, dtype=np.int32)
        lines = (codes[:, None] >> fast_tree._SHIFTS) & 15
        boards = jnp.asarray(lines.reshape(-1, 16))
        after, changed = jax.vmap(game.swipe, in_axes=(0, None))(boards, 2)
        expected = (np.asarray(after).reshape(-1, 4) << fast_tree._SHIFTS).sum(1)
        table = fast_tree._line_table()
        np.testing.assert_array_equal(table, expected)
        np.testing.assert_array_equal(table != codes, changed.reshape(-1))

    def test_spawn_and_chance_tag(self):
        states = jax.vmap(game.opening)(random.split(random.key(7), 16))
        states = states._replace(
            board=states.board.at[:, 0].set(13),
            moves=jnp.arange(32, 48),
            slots=jnp.arange(16) % 5,
            hint=jnp.arange(16) % 10 + 1,
        )
        u = random.uniform(random.key(12), (16, 5))
        for action in range(4):
            reference = jax.vmap(game.transition, in_axes=(0, None, 0))
            candidate = jax.vmap(fast_tree._lookup_transition, in_axes=(0, None, 0))
            expected = reference(states, action, u)
            actual = candidate(states, action, u)
            jax.tree.map(np.testing.assert_array_equal, actual, expected)

    def test_seeded_search(self):
        keys = random.split(random.key(91), 6)
        states = jax.vmap(game.opening)(keys)
        # Include repeated immediate wins and forced losses alongside deeper
        # searches, to exercise the different lane lengths in vmapped descent.
        board = states.board.at[0].set(jnp.array([14, 14] + [0] * 14))
        board = board.at[1].set(jnp.array([0] + [1] * 15))
        states = states._replace(board=board, hint=states.hint.at[1].set(1))
        w = network.initialize(11)
        reference = jax.jit(search.search, static_argnums=(3, 5))
        candidate = jax.jit(fast_tree.search, static_argnums=(3, 5, 6))
        for budget, explore in ((1, False), (32, True)):
            args = w, states, keys, budget, 0.995, explore
            expected = reference(*args)
            for variant in fast_tree.VARIANTS:
                with self.subTest(variant=variant, budget=budget):
                    actual = candidate(*args, variant)
                    jax.tree.map(np.testing.assert_array_equal, actual, expected)
