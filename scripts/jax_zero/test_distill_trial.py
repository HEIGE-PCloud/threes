import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import budget
from . import distill_trial as trial


class DistillationTest(unittest.TestCase):
    def test_normalization_support_and_clipped_correction(self):
        p = jnp.array([[0.625, 0.25, 0.125, 0], [0, 0, 0, 1]])
        prior = jnp.array([[0.125, 0.25, 0.625, 0], [0.5, 0.5, 0, 0]])
        expected = {
            "visits": p[0],
            "mild": p[0] ** 1.5,
            "square": p[0] ** 2,
            "correct": p[0] * jnp.array([2.0, 1.0, 0.5, 0.0]),
        }
        for method in trial.TARGETS:
            with self.subTest(method=method):
                q = trial.target(p, method, prior)
                v = expected[method]
                np.testing.assert_allclose(q[0], v / v.sum(), rtol=1e-6)
                np.testing.assert_array_equal(q[1], p[1])
                np.testing.assert_array_equal(q == 0, p == 0)
        with self.assertRaises(ValueError):
            trial.target(p, "correct")

    def test_only_policy_columns_change(self):
        rows = np.arange(34, dtype="f")[None, :]
        rows[:, 26:30] = [0.75, 0.25, 0, 0]
        boards, other = budget.pack([rows], 1)
        updated = trial.relabel(jnp.asarray(other), "square", None)
        rebuilt = np.concatenate([boards, updated], axis=1)
        np.testing.assert_array_equal(rebuilt[:, :26], rows[:, :26])
        np.testing.assert_allclose(rebuilt[0, 26:30], [0.9, 0.1, 0, 0])
        np.testing.assert_array_equal(rebuilt[:, 30:], rows[:, 30:])

    def test_frozen_inputs_cross_batch_boundary(self):
        def predict(_, x):
            self.assertEqual(x.shape[1], 26)
            return x[:, [0, 15, 16, 25]], None

        n = 8192 + 3
        rows = np.arange(n * 34, dtype="f").reshape(n, 34)
        rows[:, :16] %= 16
        boards, other = budget.pack([rows], n)
        with patch.object(trial.network, "predict", predict):
            result = trial.frozen_prior(None, boards, other)
        np.testing.assert_array_equal(result, rows[:, [0, 15, 16, 25]])

    def test_confirmation_is_paired_on_new_deals(self):
        def measure(model, valid, seed, count):
            self.assertIsNone(valid)
            self.assertEqual((seed, count), (110, 3))
            games = np.zeros((count, 4), dtype="i")
            games[:, 0] = np.arange(seed, seed + count)
            games[:, 2] = [5, 40, 800]
            games[:, 2] += model
            return games, {"mean_score": games[:, 2].mean(), "reached": []}

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(jax, "default_backend", return_value="gpu"),
            patch.object(trial.trial, "load", side_effect=[0, 7]),
            patch.object(trial, "measure", measure),
        ):
            folder = Path(d)
            settings = {"game_seed": 100, "games": 10}
            (folder / "screen.json").write_text(json.dumps({"settings": settings}))
            argv = [
                "distill_trial",
                "confirm",
                d,
                "--models",
                "visits-1000",
                "square-1000",
                "--games",
                "3",
                "--game-seed",
            ]
            with (
                patch.object(sys, "argv", [*argv, "109"]),
                patch.object(sys, "stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                trial.main()
            with patch.object(sys, "argv", [*argv, "110"]):
                trial.main()
            result = json.loads((folder / "confirm-110.json").read_text())["results"]
            self.assertEqual(result["square-1000"]["vs_control"], [7, 7, 7])
