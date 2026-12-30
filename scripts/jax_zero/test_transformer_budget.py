"""Checks for the single-refresh experiment."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import transformer_budget as tb


class TransformerBudgetTest(unittest.TestCase):
    def test_refresh_changes_training_only(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            (source / "settings.json").write_text(
                json.dumps({"discount": 0.995, "simulations": 256, "games": 2048})
            )
            pools = []
            for gen in range(376, 400):
                pool = np.zeros((2048, 34), dtype="f")
                pool[:, 31] = 1
                pool[:, 33] = gen
                pools.append(pool)
            with (
                patch.object(tb.budget, "collections", return_value=pools),
                patch.object(tb.scale, "SAMPLES", 1024),
            ):
                initial, held = tb.inputs(source, False)
                fresh, later = tb.inputs(source, True)
            for offset, (_, other, probes) in enumerate((initial, fresh)):
                np.testing.assert_array_equal(
                    np.unique(other[:, -1]), np.arange(376 + offset, 396 + offset)
                )
                np.testing.assert_array_equal(probes[0, :, -1], 397)
            np.testing.assert_array_equal(held, later)
            np.testing.assert_array_equal(np.unique(held[:, :, -1]), [398, 399])

    def test_selection_ignores_test_and_heldout(self):
        records = {
            96000: {"valid": {"total": 3.2}, "validation": {"mean": 40000}},
            144000: {"valid": {"total": 3.1}, "validation": {"mean": 20000}},
            192000: {"valid": {"total": 3.1}, "validation": {"mean": 30000}},
        }
        self.assertEqual(tb.choose(records), 192000)

    def test_learning_rate_continues_across_refresh(self):
        for step in tb.MILESTONES:
            for delta in (0, *tb.BUDGETS):
                np.testing.assert_allclose(
                    float(tb.scale.rate(step + delta)), 0.000016, rtol=1e-6
                )


class PairedTest(unittest.TestCase):
    def test_pair_by_deal_before_computing_sampling_error(self):
        from .transformer_report import compare

        scores = {(tb.SEED, 0): np.array([100, 200, 300])}
        for offset, draw in enumerate(tb.DRAWS):
            for n in tb.BUDGETS:
                scores[draw, n] = scores[tb.SEED, 0] + n // 1000 + offset - 1
        comparisons = compare(scores, 0)
        self.assertEqual(len(comparisons), 7)
        for row in comparisons:
            delta = (row["updates"] - row["baseline"]) // 1000
            self.assertEqual(row["delta"], delta)
            self.assertEqual(row["high"], delta)
            self.assertEqual(row["low"], delta)
