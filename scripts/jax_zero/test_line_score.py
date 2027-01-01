"""V6 has one normalized final score in addition to the four move logits."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import (
    game,
    learn,
    line_actor,
    line_model,
    network,
    rollout,
    scale_trial,
    search,
    v1_metrics,
)
from .test_line_model import examples


def tiny():
    return line_model.initialize(
        31, depth=1, width=6, line_hidden=12, scalar_score=True
    )


class ScoreTest(unittest.TestCase):
    def test_nonlinear_heads_preserve_symmetries_and_train(self):
        perms = learn.permutations()
        x = examples()[:2]
        x[:, 26] = 1
        x[:, 32] = game.SCORE_SCALE
        rows = jnp.asarray(x[:, perms].reshape(-1, 34))
        for p, v in ((64, 0), (0, 128), (64, 128)):
            w = line_model.initialize(
                31,
                depth=1,
                width=6,
                line_hidden=12,
                scalar_score=True,
                policy_hidden=p,
                value_hidden=v,
            )
            self.assertTrue(network.scalar_score(w))
            for name in ("blocks", "lines", "direction"):
                for a, c in zip(
                    jax.tree.leaves(tiny()[name]), jax.tree.leaves(w[name]), strict=True
                ):
                    np.testing.assert_array_equal(a, c)
            logits, values = network.forward(line_model.mixed(w), rows)
            np.testing.assert_array_equal(logits == -1e6, rows[:, 22:26] < 0)
            logits = np.asarray(logits).reshape(2, 8, 4)
            values = np.asarray(values).reshape(2, 8)
            np.testing.assert_allclose(
                logits, logits[:, 0, perms[:, 22:26] - 22], atol=2e-6
            )
            np.testing.assert_allclose(
                values, np.broadcast_to(values[:, :1], values.shape), atol=2e-6
            )
        state, stats = scale_trial.block(
            scale_trial.initial(w),
            rows[:, :16].astype("u1"),
            rows[:, 16:],
            jax.random.key(23),
            batch=8,
            steps=2,
            bf16=True,
            score_weight=1.0,
        )
        self.assertTrue(np.isfinite(stats).all())
        for k in ("policy_hidden", "value_hidden", "policy", "value"):
            self.assertTrue(np.any(w[k][0] != state[0][k][0]))

    def test_five_outputs_and_targets(self):
        self.assertEqual(game.SCORE_SCALE, 1594323)
        w = tiny()
        x = np.zeros((2, 34), "f")
        x[:, 26:30] = [[0.25] * 4, [0, 1, 0, 0]]
        x[:, 32] = [10, 1675476]
        x[:, 30:32] = [[14, 1500], [15, 1]]
        x[:, 33] = [10000, 1]
        logits, y = network.forward(w, x)
        self.assertEqual((logits.shape, y.shape), ((2, 4), (2, 1)))
        ce, mse = learn.scalar_terms(w, jnp.asarray(x))
        expected = np.square(np.asarray(y)[:, 0] - x[:, 32] / 1594323.0)
        np.testing.assert_allclose(mse, expected, rtol=1e-5)
        self.assertAlmostEqual(float(ce[0]), np.log(4), places=5)
        start = scale_trial.weighted_loss(w, jnp.asarray(x), 1.0)
        self.assertAlmostEqual(float(start), float((ce + mse).mean()), places=6)
        x[:, [30, 31, 33]] = -7
        np.testing.assert_equal(
            float(scale_trial.weighted_loss(w, jnp.asarray(x), 1.0)), float(start)
        )
        scores = v1_metrics.losses(w, np.tile(x, (512, 1)))
        self.assertEqual(set(scores), {"mse", "total", "policy"})
        self.assertAlmostEqual(scores["total"], float(start), places=5)
        self.assertAlmostEqual(scores["mse"], expected.mean(), places=5)

    def test_value_backups(self):
        # Immediate win, single empty corner with all legal swipes fatal, and
        # a nonterminal opening. Use a constant score to expose gain/discount.
        model = tiny()
        kernel, bias = model["value"]
        model["value"] = (jnp.zeros_like(kernel), jnp.full_like(bias, 1.125))
        net = line_actor.model(model, passes=1)
        states = rollout.deal(jnp.arange(3, dtype=jnp.uint32))
        win = jnp.array([14, 14, 5] + [0] * 13)
        loss = jnp.array([0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 4, 5, 6, 7, 8, 9])
        states = states._replace(
            board=states.board.at[0].set(win).at[1].set(loss),
            hint=states.hint.at[:2].set(3),
        )
        keys = jax.random.split(jax.random.key(8), 3)
        result = jax.jit(lambda m, s, k: search.search(m, s, k, 16, 0.17))(
            net, states, keys
        )
        np.testing.assert_array_equal(result.visits.sum(1), 16)
        self.assertEqual(result.policy[0].max(), 1.0)
        np.testing.assert_allclose(
            result.total.sum(1) / 16,
            [
                (1594323 + 27 + 3) / 1594323,
                (int(game.score(loss)) + 3) / 1594323,
                1.125,
            ],
            rtol=1e-6,
        )
        self.assertEqual(int(result.action[0]), int(game.actions(win)[1]))

    def test_one_update(self):
        w = tiny()
        rows = np.zeros((8, 34), "f")
        rows[:, 26:30] = 0.25
        rows[:, 32] = game.SCORE_SCALE
        state, stats = scale_trial.block(
            scale_trial.initial(w),
            rows[:, :16].astype("u1"),
            rows[:, 16:],
            jax.random.key(27),
            batch=8,
            steps=2,
            bf16=True,
            score_weight=1.0,
        )
        self.assertTrue(np.isfinite(stats).all())
        self.assertGreater(float(state[0]["value"][1][0]), 0)
        self.assertEqual(int(state[-1]), 2)
