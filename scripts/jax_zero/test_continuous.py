import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from . import actor, learn, network, rollout


def events(ids, done):
    ids = np.asarray(ids)
    rows = np.zeros((*ids.shape, 30), dtype=np.float32)
    rows[..., 16] = ids
    return rollout.Step(
        ids,
        rows,
        np.full_like(ids, 9),
        np.full_like(ids, 4),
        np.asarray(done, dtype=bool),
    )


class ContinuousTest(unittest.TestCase):
    def test_order_and_versions_across_chunks(self):
        batch = actor.Trajectories(2, 0.98)
        a = events([[1, 2], [1, 3], [1, 3]], [[0, 1], [0, 0], [0, 1]])
        b = events([[1, 4], [5, 4], [5, 6]], [[1, 0], [0, 1], [1, 1]])
        games = list(batch.push(a, 7)) + list(batch.push(b, 8))
        self.assertEqual([g.game_id for g in games], [2, 3, 1, 4, 5, 6])
        self.assertEqual([len(g.rows) for g in games], [1, 2, 4, 2, 2, 1])
        self.assertEqual(
            [(g.first_version, g.last_version) for g in games],
            [(7, 7), (7, 7), (7, 8), (8, 8), (8, 8), (8, 8)],
        )
        for g in games:
            np.testing.assert_array_equal(g.rows[:, 16], g.game_id)
            np.testing.assert_array_equal(g.rows[:, 31], np.arange(len(g.rows), 0, -1))
        self.assertFalse(batch.history)

    def test_queue_keeps_overflow_in_completion_order(self):
        args = SimpleNamespace(seed=1, batch=2, games=2, chunk=2, simulations=4)
        chunk = events([[1, 2], [3, 4]], [[1, 1], [1, 1]])
        with (
            patch.object(rollout, "start", return_value=None),
            patch.object(rollout, "chunk", return_value=(None, chunk)) as step,
            actor.Actor(args, (), 0, 0.98, 4) as producer,
        ):
            first = list(producer.take())
            producer.publish(1, ())
            second = list(producer.take())
        self.assertEqual([g.game_id for g in first + second], [1, 2, 3, 4])
        self.assertEqual(step.call_count, 1)

    def test_worker_failure_propagates(self):
        args = SimpleNamespace(seed=1, batch=2, games=2)
        with (
            patch.object(rollout, "start", side_effect=ValueError("stream failure")),
            actor.Actor(args, (), 0, 0.98, 4) as producer,
            self.assertRaisesRegex(ValueError, "stream failure"),
        ):
            list(producer.take())

    def test_recent_games_evict_at_episode_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            window = learn.Window(3)
            for i, values in enumerate(([2, 1, 1, 3, 2, 1], [2, 1, 1])):
                path = Path(folder) / f"{i}.bin"
                rows = np.zeros((len(values), 34), dtype="f")
                rows[:, 31] = values
                path.write_bytes(learn.HEADER + rows.tobytes())
                window.add(path, values.count(1))
            (replay,), n = window.device()
            self.assertEqual(n, 6)
            np.testing.assert_array_equal(replay[:n, 31], [3, 2, 1, 2, 1, 1])

    def test_fixed_and_streaming_match_for_same_game(self):
        w = network.initialize(17)
        args = SimpleNamespace(seed=84, batch=2, games=2, chunk=16, simulations=2)
        games = dict(rollout.episodes(w, 0.98, 84, 2, 2, 2, 16, True))
        with actor.Actor(args, w, 0, 0.98, 12) as producer:
            collected = {}
            while len(collected) < 12 and not games.keys() <= collected.keys():
                for g in producer.take():
                    self.assertNotIn(g.game_id, collected)
                    collected[g.game_id] = g.rows
        for key, rows in games.items():
            np.testing.assert_array_equal(rows, collected[key])

    def test_sampling_skips_padding(self):
        w = network.initialize(1)
        pool = np.zeros((8, 34), dtype="f")
        pool[:4, 26] = 1
        pool[4:] = np.nan
        _, stats = learn.train(
            w, (jax.device_put(pool),), jax.random.key(0), 0.0004, 8, 2, 4
        )
        self.assertTrue(np.isfinite(stats).all())
