import unittest
from unittest.mock import patch

import jax
import numpy as np

from . import learn, line_model
from . import line_million as study
from .test_line_model import examples


class MillionTests(unittest.TestCase):
    def test_models(self):
        for name, count in [("large", 1003963), ("base", 268251)]:
            w = line_model.initialize(42, **study.MODELS[name])
            self.assertEqual(sum(a.size for a in jax.tree.leaves(w)), count)
            if name == "base":
                for a, b in zip(
                    jax.tree.leaves(w),
                    jax.tree.leaves(line_model.initialize(42)),
                    strict=True,
                ):
                    np.testing.assert_array_equal(a, b)
            perms = learn.permutations()
            rows = examples()[:, perms].reshape(-1, 34)
            logits, values = line_model.forward(line_model.mixed(w), rows)
            logits = np.asarray(logits).reshape(3, 8, 4)
            values = np.asarray(values).reshape(3, 8, 58)
            np.testing.assert_allclose(
                logits, logits[:, 0, perms[:, 22:26] - 22], atol=3e-6
            )
            np.testing.assert_allclose(
                values, np.broadcast_to(values[:, :1], values.shape), atol=3e-6
            )

    def test_turns_reset_and_late_games(self):
        x = np.zeros((1210, 34), dtype="f")
        x[:, 31] = np.r_[np.arange(1203, 0, -1), np.arange(7, 0, -1)]
        x[:, 0] = np.arange(len(x))
        with patch.object(study.metrics, "sample", side_effect=lambda a, n, seed: a):
            panels = study.probes(x)
        np.testing.assert_array_equal(panels["opening"][:, 0], np.r_[:400, 1203:1210])
        np.testing.assert_array_equal(panels["late"][:, 0], np.arange(1200, 1203))
        np.testing.assert_array_equal(panels["overall"], x)
