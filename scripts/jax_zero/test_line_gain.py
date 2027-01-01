"""V8 returns are in normalized units for MSE and raw points in the tree."""

import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import (
    game,
    learn,
    line_actor,
    line_model,
    line_online,
    line_train,
    network,
    rollout,
    scale_trial,
    search,
    v1_metrics,
)


def tiny():
    return line_model.initialize(
        31,
        depth=1,
        width=6,
        line_hidden=12,
        scalar_score=True,
        discounted_gain=True,
        policy_hidden=8,
        value_hidden=16,
    )


class GainTests(unittest.TestCase):
    def test_settings_and_fresh_model(self):
        cfg = line_online.v8_settings("sha")
        prev = line_online.v7_settings("sha")
        for key in prev.keys() - {"actor", "architecture", "discount", "model"}:
            self.assertEqual(cfg[key], prev[key], key)
        self.assertEqual(cfg["discount"], 0.995)
        self.assertEqual(cfg["actor"]["floor"], 25000)
        self.assertEqual(cfg["actor"]["value"], "discounted_gain")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            progress, state, stream = line_online.restore(root, None, cfg)
            self.assertEqual(
                (progress, int(state[-1]), stream.history.gamma), ({}, 0, 0.995)
            )
            self.assertEqual(network.discount(state[3]), 0.995)
            self.assertTrue(network.discounted_gain(state[3]))
            self.assertEqual(state[3]["gain"][0].shape, (128, 1))
            line_actor.prepare(root, passes=6, scalar=True, gain=True, variant="base")
            self.assertEqual(
                line_actor.prepare(root, passes=6, scalar=True, gain=True), "baseline"
            )
            with self.assertRaises(ValueError):
                line_actor.prepare(root, passes=6, scalar=True)
            stream.history.gamma = 1.0
            with self.assertRaises(ValueError):
                line_actor.collect(root, 1, stream, state[3], root, passes=6)
            trial.save(root / "test.npz", state[3])
            restored = trial.restore(root / "test.npz", state[3])
            self.assertTrue(network.discounted_gain(restored))
            with self.assertRaises(ValueError):
                trial.restore(
                    root / "test.npz", line_model.initialize(31, **prev["model"])
                )

    def test_training_and_decoding(self):
        w = tiny()
        kernel, bias = w["gain"]
        w["gain"] = jnp.zeros_like(kernel), jnp.full_like(bias, 0.5)
        x = np.zeros((2, 34), "f")
        x[:, 26:30] = 0.25
        x[:, 32] = 1594323
        x[:, 33] = [2500, 350000]
        x[1, :2] = [14, 12]
        scales = np.array([25000, 25000 + 531441 + 59049])
        np.testing.assert_array_equal(game.gain_scale(x), scales)
        np.testing.assert_allclose(network.predict(w, x)[1], 0.5 * scales)
        expected = np.square(x[:, 33] / scales - 0.5)
        np.testing.assert_allclose(learn.scalar_terms(w, x)[1], expected, atol=1e-7)
        x[:, 32] = 0
        np.testing.assert_allclose(learn.scalar_terms(w, x)[1], expected, atol=1e-7)
        diag = v1_metrics.diagnostics(w, x)
        self.assertNotIn("final_mae", diag)
        self.assertAlmostEqual(diag["gain_mae"], np.abs(scales * 0.5 - x[:, 33]).mean())
        state, stats = scale_trial.block(
            scale_trial.initial(w),
            x[:, :16].astype("u1"),
            x[:, 16:],
            jax.random.key(7),
            batch=8,
            steps=2,
            bf16=True,
            score_weight=1.0,
        )
        self.assertTrue(np.isfinite(stats).all())
        self.assertTrue(np.any(w["gain"][0] != state[0]["gain"][0]))
        w["gain"] = jnp.zeros_like(kernel), jnp.full_like(bias, -1.0)
        np.testing.assert_array_equal(network.predict(w, x)[1], np.zeros(2))

    def test_replay_gain(self):
        # Exercise a non-terminal chunk boundary, then a one-move game.
        rows = np.zeros((65539, 34), "f")
        rows[:, 31] = np.r_[np.arange(len(rows) - 1, 0, -1), 1]
        rows[:, 32] = 69
        rows[-3:-1, 0] = [3, 4]
        out = learn.relabel(rows, 2, 0.995)
        line_train.check_gain(out)
        for i in (65535, -1):
            bad = out.copy()
            bad[i, 33] += 1
            with self.assertRaises(ValueError):
                line_train.check_gain(bad)
        with self.assertRaises(ValueError):
            line_train.check_gain(learn.relabel(rows, 2, 1))

    def test_search_backup_on_forced_win_loss_and_live_leaf(self):
        w = tiny()
        kernel, bias = w["gain"]
        w["gain"] = jnp.zeros_like(kernel), jnp.full_like(bias, 0.5)
        # Distinct scores after an ordinary insertion and a winning bonus.
        states = rollout.deal(jnp.arange(3, dtype=jnp.uint32))
        win = [14, 14, 5] + [0] * 13
        loss = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 4, 5, 6, 7, 8, 9]
        live = [3] + [0] * 15
        states = states._replace(
            board=jnp.array([win, loss, live]), hint=jnp.array([6, 3, 3])
        )
        keys = jax.random.split(jax.random.key(4), 3)
        r = jax.jit(lambda w, s, k: search.search(w, s, k, 1, 0.995))(w, states, keys)
        expected = [
            1594323 - 2 * 531441 + (81 + 27 + 9) / 3,
            3,
            3 + 0.995 * 0.5 * (25000 + 6),
        ]
        np.testing.assert_allclose(r.total.sum(1), expected, rtol=1e-6)
        self.assertEqual(int(r.action[0]), int(game.actions(states.board[0])[1]))
        np.testing.assert_array_equal(r.visits.sum(1), 1)
