import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import line_transfer as transfer
from . import line_transfer_report as report
from . import root_report


class TransferTest(unittest.TestCase):
    def test_deals_are_the_unit(self):
        rng = np.random.default_rng(550)
        delta = rng.normal(size=(1, 10, 4))
        base = np.zeros_like(delta)
        one = report.compare(delta, base)
        three = report.compare(delta.repeat(3, 0), base.repeat(3, 0))
        for key in root_report.METRICS:
            np.testing.assert_allclose(one["paired"][key], three["paired"][key])
        with self.assertRaises(ValueError):
            report.compare(delta, base.repeat(2, 0))

    def test_different_teacher_targets_same_observations(self):
        x = np.arange(3 * 26, dtype="f").reshape(3, 26)
        q = {
            name: np.eye(4, dtype="f")[np.full(3, i)]
            for i, name in enumerate(transfer.teachers.METHODS)
        }
        with (
            patch.object(transfer.data, "ROWS", 3),
            patch.object(transfer.data, "ROUNDS", 2),
            patch.object(transfer, "panel", return_value=(x, q)),
        ):
            inputs, rows, targets = transfer.dataset({})
        np.testing.assert_array_equal(rows, np.tile(x, (2, 1)))
        for method, (board, other) in inputs.items():
            np.testing.assert_array_equal(board, rows[:, :16])
            np.testing.assert_array_equal(other[:, :10], rows[:, 16:26])
            np.testing.assert_array_equal(other[:, 10:14], np.tile(q[method], (2, 1)))
            np.testing.assert_array_equal(other[:, 10:14], targets[method])
            np.testing.assert_array_equal(other[:, 14:], 0)

    def test_no_partial_averages_and_check_deals(self):
        g = np.array([[701, 300, 1000, 12], [702, 250, 1200, 13], [703, 150, 50, 6]])
        cfg = {
            "seeds": [1, 2],
            "teachers": ["baseline", "scaled"],
            "students": ["base", "latent"],
            "games": 3,
            "deal": 701,
            "probes": [100],
        }
        data = {"settings": cfg, "results": {}}
        with tempfile.TemporaryDirectory() as d:
            np.save(Path(d) / "original.npy", g)
            for seed in cfg["seeds"]:
                for i, student in enumerate(cfg["students"]):
                    for j, teacher in enumerate(cfg["teachers"]):
                        name = report.tag(student, teacher, seed, 100)
                        path = Path(d) / f"{name}.npy"
                        np.save(path, g + [0, 0, seed + i * 10 + j * 50, 0])
                        data["results"][name] = {}
                results = report.summarize(d, data)["100"]
                if seed == 1:
                    self.assertFalse(results)
            pair = results["latent-scaled"]
            self.assertEqual(pair["vs_base-scaled"]["score_delta_per_seed"], [10, 10])
            self.assertEqual(
                pair["vs_latent-baseline"]["paired"]["score"], [50, 50, 50]
            )
            np.save(path, g[::-1])
            with self.assertRaises(AssertionError):
                report.summarize(d, data)
