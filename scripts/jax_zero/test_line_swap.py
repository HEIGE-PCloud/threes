import unittest

import jax
import numpy as np

from . import line_model, line_swap, network
from .test_line_model import examples


class SwapTests(unittest.TestCase):
    def test_paired_interaction(self):
        panels = {}
        for k, score in zip(line_swap.NAMES, [100, 200, 125, 275], strict=True):
            panels[k] = np.array([[3, 11, score, 8], [4, 10, score + 5, 9]])
        e = line_swap.effects(panels)
        self.assertEqual(e["interaction"], [50] * 3)
        self.assertEqual(e["value_at_quarter_policy"], [75] * 3)
        self.assertEqual(e["policy_at_full_value"], [100] * 3)
        panels["qf"] = panels["qf"][::-1]
        with self.assertRaises(AssertionError):
            line_swap.effects(panels)

    def test_outputs_are_from_correct_models(self):
        predict = jax.jit(network.predict)
        first, second = [line_model.mixed(line_model.initialize(i)) for i in range(2)]
        obs = examples()[:2, :26]
        p1, v1 = predict(first, obs)
        p2, v2 = predict(second, obs)
        self.assertFalse(np.array_equal(p1, p2))
        self.assertFalse(np.array_equal(v1, v2))
        p, v = predict(network.SplitPrediction(first, second), obs)
        np.testing.assert_allclose(p, p1, rtol=1e-6)
        np.testing.assert_allclose(v, v2, rtol=1e-6)
