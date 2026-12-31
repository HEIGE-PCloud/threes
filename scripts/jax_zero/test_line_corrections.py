import unittest

import numpy as np

from . import line_corrections as c


class PanelTest(unittest.TestCase):
    def test_confirm(self):
        prior = np.tile([0.7, 0.1, 0.1, 0.1], (5, 1))
        y = np.array(
            [[0, 1, 0, 0], [0, 1, 0, 0], [0.5, 0.5, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]]
        )
        z = y.copy()
        z[1] = [0, 0, 1, 0]
        z[4] = [0, 0.5, 0.5, 0]
        ok = c.confirmed(
            prior, y, z, np.array([1, 1, 1, 0, 1]), np.array([1, 2, 1, 0, 1])
        )
        np.testing.assert_array_equal(ok, [True, False, False, False, False])

    def test_absolute_turn(self):
        rows = np.zeros((6, 34))
        rows[:, 31] = [3, 2, 1, 2, 1, 1]
        ep = np.array([[102, 3], [100, 2], [107, 1]])
        _, turn, deal = c.sample(rows, ep, 6, np.random.default_rng(1))
        self.assertEqual(
            sorted(zip(deal, turn)),
            [(100, 0), (100, 1), (102, 0), (102, 1), (102, 2), (107, 0)],
        )

    def test_uniform_retains_agreements_only_for_training(self):
        from pathlib import Path
        from unittest.mock import patch

        from . import game

        n = 4
        rows = np.zeros((n, 34), dtype="f")
        turns = np.arange(n)
        ids = np.arange(n)
        p = np.broadcast_to([1.0, 0.0, 0.0, 0.0], (n, 4))
        chosen = np.zeros(n, int)
        states = game.State(*(np.zeros(n) for _ in range(5)))
        with (
            patch.object(c, "BATCH", n),
            patch.object(c, "SIZES", {"train": n, "held": n}),
            patch.object(c.efficiency, "decode", return_value=states),
            patch.object(c, "evaluate", return_value=(rows[:, :26], p, p, chosen)),
            patch.object(c, "progress"),
        ):
            panel = c.collect(None, "train", rows, turns, ids, Path("."), uniform=True)
            np.testing.assert_array_equal(panel["rows"][:, 26:30], p)
            for group, uniform in [("train", False), ("held", True)]:
                with self.assertRaisesRegex(RuntimeError, "insufficient"):
                    c.collect(None, group, rows, turns, ids, Path("."), uniform=uniform)
