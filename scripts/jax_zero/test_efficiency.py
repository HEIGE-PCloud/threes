import io
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from . import efficiency, efficiency_trial, game, v1_stream


class MeasurementTest(unittest.TestCase):
    def test_decode_and_partitions(self):
        # Check counter, hint and pre-move indices across uneven, interleaved
        # episode lengths. Terminal rows have remaining count one.
        keys = jax.random.split(jax.random.key(28), 6)
        states = jax.vmap(game.opening)(keys)
        states = states._replace(
            moves=np.array([0, 1, 0, 0, 1, 2], np.int32),
            hint=np.arange(4, 10, dtype=np.int32),
            slots=np.arange(6, dtype=np.int32),
        )
        obs = jax.vmap(lambda s: game.observation(s, game.actions(s.board)[0]))(states)
        replay = np.zeros((6, 34), "f")
        replay[:, :26] = obs
        replay[:, 31] = [2, 1, 1, 3, 2, 1]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            episodes = np.zeros((3, 7), dtype=np.int64)
            episodes[:, 1] = [2, 3, 1]
            episodes[:, 6] = [0, 1, 0]
            np.save(root / "episodes.npy", episodes)
            for held in (False, True):
                blob = io.BytesIO()
                v1_stream.put(blob, replay[:3], replay[3:])
                blob.seek(0)
                with patch.object(
                    v1_stream, "compressed", return_value=nullcontext(blob)
                ):
                    rows, turns = efficiency.replay(root, held)
                part = slice(3, 6) if held else slice(0, 3)
                recovered = efficiency.decode(rows, turns)
                for value, original in zip(recovered, states, strict=True):
                    np.testing.assert_array_equal(value, original[part])

    def test_paired(self):
        a = np.array([[1, 0, 3], [2, 0, 180]])
        b = np.array([[1, 0, 6], [2, 0, 183]])
        self.assertEqual(efficiency_trial.paired(b, a), [3, 3, 3])
        with self.assertRaises(ValueError):
            efficiency_trial.paired(b, a[::-1])

    def test_measurement_counts(self):
        x = np.array([[0, 1], [1, 0], [0.3, 0.7]])
        p = efficiency.compare((x, np.zeros(3)), (x[::-1], np.ones(3)), True)
        self.assertEqual(p["action_changes"], 0)
        self.assertEqual(p["mean_value_delta"], 1)
        self.assertEqual(
            efficiency.compare((1 - x, np.zeros(3)), (x, np.ones(3)), True)[
                "action_changes"
            ],
            3,
        )
