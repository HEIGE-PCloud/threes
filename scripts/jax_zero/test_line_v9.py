"""V9 must preserve the V8 checkpoint and the winning frozen teacher."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from . import line_actor, line_online, line_progress, rollout, root_trial, v1, v1_stream
from .test_line_gain import tiny


class V9Tests(unittest.TestCase):
    def test_endgame_settings(self):
        cfg = line_online.v9_settings("test", endgame_after=37)
        schedule = cfg.pop("endgame")
        self.assertEqual(cfg, line_online.v9_settings("test"))
        self.assertEqual(schedule["after_generation"], 37)
        self.assertEqual(schedule["simulations"], 256)
        self.assertEqual(
            schedule["tiers"],
            [
                {"tile": 3072, "simulations": 384},
                {"tile": 6144, "simulations": 512},
            ],
        )
        self.assertEqual(
            v1.search_counts(8, {384: 5, 512: 2}),
            {
                "search_counts": {"256": 3, "384": 3, "512": 2},
                "mean_simulations": 368,
            },
        )
        with self.assertRaises(ValueError):
            line_online.v9_settings("test", endgame_after=11)

    def test_endgame_visits(self):
        # Force overflow and a partial batch at both tiers, including an
        # immediately winning pair and a padded lane whose real board is late.
        ranks = np.array([12, 14, 14, 13, 14, 12, 13, 13, 14], dtype=np.int32)
        w = tiny()
        keys = jax.random.split(jax.random.key(432), len(ranks))
        s = rollout.start(np.uint32(1234), len(ranks)).states
        s = s._replace(board=s.board.at[:, 0].set(ranks).at[1, 1].set(14))

        @jax.jit
        def run(weights, states, rng):
            return root_trial.endgame(weights, states, rng, 256, True, widths=(3, 1))

        result, mask = jax.device_get(run(w, s, keys))
        np.testing.assert_array_equal(mask, ranks >= 14)
        np.testing.assert_array_equal(result.visits.sum(1), (ranks - 10) * 128)
        np.testing.assert_allclose(result.policy.sum(1), 1, atol=1e-6)
        self.assertEqual(result.policy[1].max(), 1)
        for rank, budget in [(12, 256), (13, 384), (14, 512)]:
            reference = jax.jit(
                lambda weights, states, rng, budget=budget: root_trial.run(
                    weights, states, rng, budget, method="scaled", explore=True
                )
            )
            expected = jax.device_get(reference(w, s, keys))
            for actual, target in zip(result, expected, strict=True):
                np.testing.assert_allclose(
                    actual[ranks == rank], target[ranks == rank], rtol=1e-5, atol=1e-5
                )
        for rank in [12, 13, 14]:
            uniform = s._replace(board=s.board.at[:, :2].set(rank))
            result, mask = jax.device_get(run(w, uniform, keys))
            np.testing.assert_array_equal(result.visits.sum(1), (rank - 10) * 128)
            np.testing.assert_array_equal(mask, rank == 14)

    def test_counts_use_pre_move_board(self):
        stream = v1_stream.Games(1234, 3)
        rows = np.zeros((2, 3, 30), dtype=np.float32)
        rows[:, :, 15] = [[12, 13, 14], [13, 14, 14]]
        post = np.array([[13, 14, 14], [13, 14, 14]])
        events = rollout.Step(np.ones_like(post), rows, post, post, post == 15)
        with patch.object(rollout, "chunk", return_value=(stream.stream, events)):
            counts = stream.advance(None, 37, chunk=2, tree=rollout.ENDGAME_TREE)
        self.assertEqual(counts, {384: 5, 512: 3})
        self.assertEqual(
            v1.search_counts(6, counts)["search_counts"], {"256": 1, "384": 2, "512": 3}
        )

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
