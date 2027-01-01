import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import game, rollout, search
from . import root_trial as trial
from .test_line_gain import tiny


def position():
    return game.State(
        jnp.array([0, 3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 3, 3, 0, 0, 0]),
        jnp.int32(2),
        jnp.array([1, 0, 2]),
        jnp.int32(8),
        jnp.int32(21),
    )


class RootTest(unittest.TestCase):
    def test_exact_chance_marginals(self):
        state = position()
        for slots, expected in (
            (0, {1: 1 / 3, 3: 2 / 3}),
            (1, {9: 1 / 4, 8: 1 / 4, 7: 1 / 4, 6: 1 / 4}),
            (4, {1: 1 / 4, 3: 1 / 2, 9: 1 / 16, 8: 1 / 16, 7: 1 / 16, 6: 1 / 16}),
        ):
            s = state._replace(
                board=state.board.at[1].set(12),
                hint=jnp.int32(7 if slots == 0 else 2),
                moves=jnp.int32(43),
                slots=jnp.int32(slots),
            )
            meta = trial.support(s, 2)
            n = int(meta.size)
            draws, weights = jax.vmap(trial.enumerate_draw, (None, 0))(
                meta, jnp.arange(n)
            )
            self.assertTrue(((draws >= 0) & (draws < 1)).all())
            after, tags = jax.vmap(game.transition, (None, None, 0))(s, 2, draws)
            self.assertEqual(len(np.unique(tags)), n)
            self.assertEqual(n, 3 * len(expected) * (3 if slots == 0 else 1))
            np.testing.assert_allclose(weights.mean(), 1, atol=1e-6)
            for hint, prob in expected.items():
                self.assertAlmostEqual(
                    float(weights[after.hint == hint].sum() / n), prob, places=6
                )

    def test_exact_first_round_matches_exhaustive_expectation(self):
        # All four actions move three lines, with two possible next hints.
        # Six evaluations per move exhaust the support in the first round.
        s = position()
        w = tiny()
        states = jax.tree.map(lambda a: a[None], s)

        def play(k):
            return trial.run(w, states, k, 48, method="stratified")

        out = jax.jit(play)(jax.random.split(jax.random.key(41), 1))
        np.testing.assert_array_equal(np.sort(out.visits[0]), [6, 6, 18, 18])
        for action in np.flatnonzero(np.asarray(out.visits[0]) == 6):
            draws = jnp.array(
                [
                    [(line + 0.5) / 3, 0.5, 0.5, 0.5, u]
                    for line in range(3)
                    for u in (0.2, 0.6, 0.9)
                ]
            )
            nxt, _ = jax.vmap(game.transition, (None, None, 0))(s, action, draws)
            _, ev = search.evaluate(w, nxt)
            expected = (
                ev.points - game.score(s.board) + game.GAIN_DISCOUNT * ev.value
            ).mean()
            np.testing.assert_allclose(
                out.total[0, action] / 6, expected, rtol=1e-4, atol=1e-4
            )

    def test_fallback_and_budget(self):
        state = position()
        supports = jax.vmap(trial.support, (None, 0))(state, jnp.arange(4))
        for limit, visit, use in [(5, 0, False), (6, 0, True), (6, 6, False)]:
            _, exact, weight = trial.chance(supports, 0, jnp.full(4, visit), limit, -1)
            self.assertEqual(bool(exact), use)
            if not use:
                self.assertEqual(float(weight), 1.0)
        states = rollout.start(np.uint32(60), 4).states
        win = jnp.array([14, 14, 0, 0] + [0] * 12)
        states = states._replace(board=states.board.at[0].set(win))
        keys = jax.random.split(jax.random.key(12), 4)
        w = tiny()
        for method in trial.METHODS:
            run = jax.jit(trial.run, static_argnames=("simulations", "method"))
            out = run(w, states, keys, 256, method=method)
            np.testing.assert_array_equal(out.visits.sum(1), 256)
            self.assertEqual(int(out.action[0]), 2)
            self.assertTrue(jnp.isfinite(out.total).all())
            self.assertTrue(jnp.isfinite(out.policy).all())
            np.testing.assert_allclose(out.policy.sum(1), 1.0, atol=1e-6)
            np.testing.assert_array_equal(
                out.visits[1:] > 0, out.observation[1:, 22:26] == 0
            )
            np.testing.assert_array_equal(out.policy[out.observation[:, 22:26] < 0], 0)
