import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jax
import numpy as np

from . import line_label_trial as trial


class LabelsTest(unittest.TestCase):
    def test_replay_key(self):
        ids = np.array([1801000050, 1801000400], dtype="u4")
        t = np.array([0, 1959], dtype="i")
        keys = trial.replay_keys(ids, t)
        for j in range(2):
            expected = jax.random.split(
                jax.random.fold_in(jax.random.key(ids[j]), t[j] + 1)
            )
            np.testing.assert_array_equal(
                jax.random.key_data(keys[j]), jax.random.key_data(expected[0])
            )

    def test_recover_only_policy(self):
        x = np.zeros((3, 34), dtype="f")
        x[:, 26] = 1
        y = x.copy()
        y[:, 26:28] = [0, 1]
        with (
            TemporaryDirectory() as temp,
            patch.object(
                trial.data,
                "candidates",
                side_effect=lambda *_: iter([("train", x, np.arange(3), np.arange(3))]),
            ),
        ):
            folder = Path(temp)

            def save():
                np.savez(
                    folder / "train.npz", rows=y, turn=np.arange(3), deal=np.arange(3)
                )

            save()
            got, _, _ = trial.original(None, 31, folder, folder)
            np.testing.assert_array_equal(got, x)
            y[2, 31] = 3
            save()
            with self.assertRaises(AssertionError):
                trial.original(None, 31, folder, folder)
