import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from . import line_balance as lb
from . import line_model
from .test_line_model import examples


class BalanceTest(unittest.TestCase):
    def test_metrics(self):
        stats = np.array([[4, 64, 16], [4, 64, -16]])
        m = lb.metrics(stats, 0.25)
        self.assertEqual(m["opposed"], 0.5)
        self.assertEqual(m["cosine"], 0.0)
        self.assertEqual(m["weighted_ratio"], 1.0)
        self.assertEqual(m["rms_ratio"], 4.0)
        a = {
            "trunk": jnp.array([1.0, 2.0]),
            "policy": jnp.ones(8),
            "value": jnp.ones(58),
        }
        self.assertEqual(float(lb.inner(a, a)), 5.0)

    def test_real_vjp(self):
        x = examples()[:2]
        x[:, 26] = 1
        x[:, 30:] = [12, 200, 100000, 10000]
        stats = np.asarray(lb.gradients(line_model.initialize(3), x))
        m = lb.metrics([stats], 1.0)
        self.assertLessEqual(abs(m["cosine"]), 1.00001)
        self.assertGreater(m["weighted_ratio"], 0)

    def test_holdout_exclusion(self):
        episodes = np.zeros((1, 7), dtype=np.int64)
        episodes[0, 1] = 4

        def get(path):
            n = int(path.parent.name[-2:])
            nxt = np.full((4, 34), n, "f")
            return nxt if get.training else -nxt

        get.training = False

        def read(path):
            get.training = not get.training
            return get(path)

        with (
            patch.object(lb, "SAMPLES", 12),
            patch.object(lb.distill_trial, "verified"),
            patch.object(lb.np, "load", return_value=episodes),
            patch.object(
                lb.v1_stream,
                "compressed",
                side_effect=lambda path, _: nullcontext(path),
            ),
            patch.object(lb.v1_stream, "get", side_effect=read),
        ):
            for (train, held), (_, first, last, *_) in zip(
                lb.sample(Path(), 1), lb.GROUPS, strict=True
            ):
                for x in (train, -held):
                    self.assertEqual(x.shape, (12, 34))
                    self.assertTrue(np.all((x >= first) & (x <= last)))
