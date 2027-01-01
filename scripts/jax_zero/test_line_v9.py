"""V9 must preserve the V8 checkpoint and the winning frozen teacher."""

import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np

from . import line_actor, line_online, line_progress, rollout, root_trial
from .test_line_gain import tiny


class V9Tests(unittest.TestCase):
    def test_continuation_only(self):
        cfg = line_online.v9_settings("test")
        old = line_online.v8_settings("test")
        for k in old.keys() - {"architecture", "actor"}:
            self.assertEqual(cfg[k], old[k], k)
        self.assertEqual(cfg["scaled_after"], 12)
        self.assertEqual(
            cfg["actor"]["search"], {"tree": "root-scaled", "simulations": 256}
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "V8 Gen 12"):
                line_online.restore(root, None, cfg)
            opts = {"passes": 6, "scalar": True, "gain": True}
            line_actor.prepare(root, variant="root-scaled", **opts)
            self.assertEqual(line_actor.prepare(root, **opts), "root-scaled")
            with self.assertRaises(ValueError):
                line_actor.prepare(root, variant="base", **opts)
            with self.assertRaises(ValueError):
                line_actor.settings("root-scaled", 6, scalar=True)

    def test_root_policy(self):
        w = tiny()
        keys = jax.random.split(jax.random.key(584), 32)
        states = rollout.start(np.uint32(5600), 32).states

        @jax.jit
        def run(weights, s, k):
            def policy(noise):
                return rollout.policy(weights, s, k, 256, 0.995, noise, "root-scaled")[
                    0
                ]

            return (
                root_trial.run(weights, s, k, 256, method="scaled"),
                policy(False),
                policy(True),
            )

        frozen, quiet, noisy = jax.device_get(run(w, states, keys))
        for actual, expected in zip(quiet, frozen, strict=True):
            np.testing.assert_array_equal(actual, expected)
        self.assertTrue((quiet.visits != noisy.visits).any())
        np.testing.assert_array_equal(noisy.visits.sum(1), 256)
        np.testing.assert_array_equal(noisy.policy, noisy.visits / 256)
        self.assertFalse(noisy.policy[noisy.observation[:, 22:26] < 0].any())
        self.assertTrue(np.isfinite(noisy.total).all())

    def test_cross_generation_probe(self):
        games = np.array(
            [
                [4, 20, 0, 0, 9, 12, 0],
                [6, 5, 0, 0, 11, 11, 1],
                [10, 4, 0, 0, 12, 12, 1],
                [11, 5, 0, 0, 12, 12, 0],
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "gen-0013"
            first.mkdir()
            np.save(first / "episodes.npy", games)
            stats, fresh = line_progress.record(
                root, first, 13, 12, 2, {"4": 15, "6": 5}, [range(25)] * 2
            )
            self.assertEqual(stats["scaled_positions"], 10)
            self.assertEqual(stats["scaled_replay_fraction"], 0.2)
            np.testing.assert_array_equal(fresh, np.arange(5, 9))
            line_online.v1.save(first / "metrics.json", stats)
            later = root / "gen-0014"
            later.mkdir()
            games[:, 0] += 100
            np.save(later / "episodes.npy", games)
            stats, fresh = line_progress.record(
                root, later, 14, 12, 2, {"106": 3}, [range(25)] * 2
            )
            self.assertEqual(stats["scaled_replay_fraction"], 0.7)
            np.testing.assert_array_equal(fresh, np.arange(3, 9))

    def test_correction_accounting(self):
        rows = np.zeros((4, 34))
        rows[:, 0] = [6, 9, 11, 12]
        rows[:, 26] = 1.0
        rows[3, 26:28] = 0.5
        rows[:, 33] = [4, 5, 6, 7]
        before = np.eye(4)[[1, 0, 2, 1]]
        after = np.eye(4)[[0, 1, 2, 1]]
        stats = line_progress.summarize(rows, before, after, np.arange(4))
        self.assertEqual(stats["unique"], 3)
        self.assertEqual(stats["disagreements"], 2)
        self.assertEqual(stats["learned"], 1)
        self.assertEqual(stats["lost"], 1)
        self.assertEqual(stats["gain"]["opening"]["actual"], 4.5)
