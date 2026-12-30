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
    def test_score_weight_leaves_policy_and_auxiliary_unchanged(self):
        parts = tuple(jnp.full((2,), i) for i in [3.0, 4.0, 8.0, 12.0])
        with patch.object(trial.scale_trial.learn, "loss_terms", return_value=parts):
            self.assertEqual(
                float(trial.scale_trial.weighted_loss(None, None, 1.0)), 14.0
            )
            self.assertEqual(
                float(trial.scale_trial.weighted_loss(None, None, 0.25)), 8.0
            )

    def test_scratch_students_share_state_and_use_frozen_teacher(self):
        teacher = (1, 2, 3, "frozen", 5000)
        student = (4, 5, 6, "new", 0)
        games = np.zeros((2, 4), dtype="i")
        rows = np.zeros((2, 18), dtype="f")
        rows[:, 10:14] = [0.75, 0.25, 0, 0]
        boards = np.zeros((2, 16), dtype="u1")
        held = np.zeros((2, 34), dtype="f")
        seen = []
        weights = []

        def update(state, b, tail, key, **kwargs):
            self.assertFalse(kwargs["online"])
            self.assertEqual(state, student)
            seen.append(np.asarray(tail))
            weights.append(kwargs["score_weight"])
            return state, np.ones((1, 3))

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(trial.jax, "default_backend", return_value="gpu"),
            patch.object(trial, "verified"),
            patch.object(
                trial, "data", return_value=((boards, jnp.asarray(rows)), held)
            ),
            patch.object(trial.trial, "restore", return_value=teacher),
            patch.object(trial.trial, "init", side_effect=lambda name, seed: name),
            patch.object(trial.trial, "save"),
            patch.object(
                trial.scale_trial,
                "initial",
                side_effect=lambda name: student if name == "lines" else teacher,
            ),
            patch.object(trial.scale_trial, "block", side_effect=update),
            patch.object(trial.attention, "mixed", side_effect=lambda x: x),
            patch.object(
                trial, "frozen_prior", return_value=jnp.full((2, 4), 0.25)
            ) as prior,
            patch.object(
                trial,
                "measure",
                side_effect=lambda *args: (games, {"mean_score": 0, "reached": []}),
            ),
            patch.object(
                sys,
                "argv",
                [
                    "distill_trial",
                    "fit",
                    d,
                    str(Path(d) / "out"),
                    "--scratch-lines",
                    "--methods",
                    "visits",
                    "correct",
                    "quarter",
                    "--steps",
                    "1000",
                    "--games",
                    "2",
                ],
            ),
        ):
            trial.main()
            self.assertEqual(prior.call_args.args[0], "frozen")
            np.testing.assert_array_equal(seen[1], rows)
            self.assertGreater(seen[2][0, 10], seen[1][0, 10])
            np.testing.assert_array_equal(seen[3], rows)
            self.assertEqual(weights, [1.0, 1.0, 1.0, 0.25])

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
