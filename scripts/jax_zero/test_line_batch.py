import unittest
from types import SimpleNamespace

import numpy as np

from . import line_batch as batch
from . import replay_age


class Ages(unittest.TestCase):
    def test_reconstruct_boundaries_and_pending_game(self):
        # Lane 1 finishes before lane 0. Its replacement ends on the same
        # tick as lane 0. A completed game is carried into the next fit.
        games = np.array(
            [
                [11, 1, 0, 0, 0, 0, 1],
                [10, 3, 0, 0, 0, 0, 0],
                [12, 2, 0, 0, 0, 0, 0],
                [13, 2, 0, 0, 1, 1, 0],
                [14, 3, 0, 0, 1, 1, 0],
            ]
        )
        edges = [0, 3, 6]
        start, stop = replay_age.timeline(games, 10, 2, edges)
        np.testing.assert_array_equal(start, [0, 0, 1, 3, 3])
        np.testing.assert_array_equal(stop, [1, 3, 3, 5, 6])
        h = replay_age.ages(start[1:], stop[1:], edges, np.array([0, 1, 1, 1]))
        self.assertEqual(h["positions_by_age"], [8, 2])
        games[1, 5] = 1
        with self.assertRaises(ValueError):
            replay_age.timeline(games, 10, 2, edges)

    def test_count_moves_across_multiple_versions(self):
        h = replay_age.ages(
            np.array([1, 3]), np.array([6, 7]), [0, 2, 5, 7], np.array([2, 2])
        )
        self.assertEqual(h["positions_by_age"], [3, 5, 1])
        self.assertAlmostEqual(h["mean"], 7 / 9)
        with self.assertRaises(ValueError):
            replay_age.ages(np.array([1]), np.array([6]), [0, 2, 5, 7], np.array([1]))


class Batches(unittest.TestCase):
    def test_all_widths_preserve_the_same_boards_and_keys(self):
        keys = np.arange(batch.SIZE)

        def search(w, states, part):
            np.testing.assert_array_equal(states["x"], part + 1)
            return SimpleNamespace(
                action=part % 4,
                policy=np.ones(len(part)),
                visits=np.full((len(part), 1), batch.SIMS),
            ), None

        for width in batch.WIDTHS:
            parts = batch.split({"x": keys + 1}, keys, width)
            self.assertEqual(len(parts), batch.SIZE // width)
            _, outs = batch.timed(search, None, parts)
            np.testing.assert_array_equal(batch.compare(outs), keys % 4)
        with self.assertRaises(ValueError):
            batch.split(keys, keys, 3)

    def test_paired_timings_within_each_depth(self):
        rows = {
            f"{d}-{w}": {"passes": d, "seconds": [d * 8192 / w] * batch.ROUNDS}
            for d in batch.MODELS
            for w in batch.WIDTHS
        }
        batch.summarize(rows)
        self.assertEqual(rows["6-2048"]["relative_rate"], 0.25)
        self.assertEqual(rows["3-4096"]["rate_range"], [0.5, 0.5])
        for column in zip(
            *(batch.line_speed.order(list(rows), i) for i in range(batch.ROUNDS)),
            strict=True,
        ):
            self.assertTrue(all(column.count(name) == 2 for name in rows))
