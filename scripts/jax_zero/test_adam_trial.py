import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import adam_trial, budget, compare_adam, learn, network


class TrialTest(unittest.TestCase):
    def test_adam_clock_is_independent_of_sampling_and_schedule(self):
        # Constant gradients make the bias-corrected step equal to the LR.
        def sample(key, t):
            return jnp.full((1, 34), t), key

        def loss(w, rows):
            return w[0] + rows[0, 0]

        state = tuple((jnp.asarray(x),) for x in (1.0, 1 - 0.9**10, 1 - 0.999**10))
        ticks = jnp.array([1, 2])
        with patch.object(learn, "loss", loss):
            for carry in (False, True):
                start, offset = adam_trial.restart(state, carry, 10)
                self.assertEqual(offset, 10 if carry else 0)
                for fraction, expected in ((1.0, 0.92), (0.2, 0.96)):
                    result, stats = learn.scan_updates(
                        start,
                        sample,
                        jax.random.key(7),
                        0.1,
                        2,
                        ticks,
                        adam_offset=offset,
                        start_fraction=fraction,
                    )
                    self.assertAlmostEqual(float(result[0][0]), expected, places=5)
                    self.assertEqual(float(stats[0, 0]), 2)

    def test_pairing_and_weighting(self):
        counts = np.array([2, 1, 3])
        data = {"a": np.array([4, 1, 6]), "b": np.array([6, 1, 6])}
        a, b, effect, low, high = next(
            compare_adam.effects(data, counts, np.random.default_rng(123))
        )
        self.assertEqual((a, b), ("a", "b"))
        self.assertAlmostEqual(effect, 2 / 6)
        self.assertEqual((low, high), (0, 1))

    def test_two_cycles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "window": 2,
                "train_batch": 8,
                "steps": 4,
                "games": 1,
                "validation_games": 1,
                "seed": 30,
                "discount": 0.995,
                "continuous": True,
            }
            (root / "settings.json").write_text(json.dumps(cfg))
            for i in range(1, 6):
                folder = root / f"gen-{i:04}"
                folder.mkdir()
                rows = np.zeros((8 + i, 34), dtype="<f4")
                rows[:, 0] = i
                rows[:, 26] = 1
                rows[:, 31] = np.arange(len(rows), 0, -1)
                (folder / "self.bin").write_bytes(learn.HEADER + rows.tobytes())
                np.save(folder / "episodes.npy", np.array([[i]]))
                meta = {
                    "generation": i,
                    "updates": 4,
                    "replay_rows": 15 + 2 * i,
                    "learning_rate": 0.0002,
                }
                (folder / "metrics.json").write_text(json.dumps(meta))
            network.save(root / "gen-0001/model.npz", network.initialize(7), 0.995)
            out = root / "results"
            with patch.object(budget, "greedy", return_value=np.array([[1, 234]])):
                adam_trial.run(
                    SimpleNamespace(
                        source=root,
                        output=out,
                        generation=2,
                        cycles=2,
                        samples=8,
                        block=2,
                        require_gpu=False,
                        games=None,
                    )
                )
            with (out / "curves.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            self.assertEqual(
                len(
                    {
                        r["valid_total"]
                        for r in rows
                        if r["generation"] == "3" and r["updates"] == "0"
                    }
                ),
                1,
            )
            for name in adam_trial.ARMS:
                branch = [r for r in rows if r["arm"] == name]
                self.assertEqual(branch[2]["valid_total"], branch[3]["valid_total"])
                with np.load(out / f"loss-{name}-4.npz") as dist:
                    self.assertAlmostEqual(
                        dist["sums"][0, 0] / 8, float(branch[-1]["valid_total"])
                    )
            self.assertEqual(
                len(
                    {
                        r["valid_total"]
                        for r in rows
                        if r["generation"] == "4" and r["updates"] == "4"
                    }
                ),
                4,
            )
            compare_adam.compare(out)
            with (out / "paired-effects.csv").open() as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len(pairs), 24)
            for row in pairs:
                if row["metric"] == "greedy":
                    self.assertEqual(float(row["difference"]), 0)
            np.save(out / "scores-reset-3.npy", np.array([[2, 234]]))
            with self.assertRaisesRegex(ValueError, "mismatched greedy"):
                compare_adam.compare(out)
            np.save(root / "gen-0005/episodes.npy", np.array([[2]]))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                budget.collections(root, 1, 5, 1)
