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
