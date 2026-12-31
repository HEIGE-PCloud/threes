import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from . import line_model, line_online, v1
from . import line_sync as sync
from . import scale_trial as scale


class SyncTest(unittest.TestCase):
    def test_config(self):
        cfg = sync.settings("test")
        self.assertEqual(
            (cfg["epochs"], cfg["games"], cfg["extra"], cfg["window"]), (2, 4096, 0, 0)
        )
        self.assertFalse(cfg["continuous"])
        self.assertEqual(cfg["actor"]["batch"], 4096)
        self.assertEqual(cfg["actor"]["search"]["simulations"], 256)
        self.assertEqual(cfg["validation_simulations"], 0)
        self.assertEqual(cfg["initial_age"], 384000)

    def test_shuffled_coverage(self):
        for count in (1, 7, 8, 9, 37, 97):
            for epoch in (0, 1):
                order = sync.epoch_order(count, 8, [42, 7, epoch])
                np.testing.assert_array_equal(
                    np.sort(order[order >= 0]), np.arange(count)
                )
                self.assertEqual(order.shape, ((count + 7) // 8, 8))
                self.assertTrue((order[:, 0] >= 0).all())
                self.assertLessEqual(np.ptp((order >= 0).sum(1)), 1)
        self.assertFalse(np.array_equal(order, sync.epoch_order(count, 8, [42, 7, 0])))

    def test_complete_before_training(self):
        # Emit predictable first terminals including one exactly on a chunk
        # boundary. Padded lanes and repeated terminal flags cannot leak in.
        lengths = np.array([18, 2, 4, 8, 19, 1, 5, 9])
        seed = line_online.SEED + 8
        widths = []

        def advance(stream, model):
            ids = np.asarray(stream.ids)
            slots = ids.astype(int) - seed
            widths.append(len(ids))
            t = 8 * (len(widths) - 1) + np.arange(1, 9)[:, None]
            done = t >= lengths[slots]
            rows = np.zeros((*done.shape, 30), dtype="f")
            rows[:, :, 0] = slots
            rows[:, :, 26] = 1
            return stream, sync.rollout.Step(
                np.broadcast_to(ids, done.shape),
                rows,
                np.broadcast_to(t, done.shape),
                np.full(done.shape, 7),
                done,
            )

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(sync, "GAMES", 8),
            patch.object(sync, "WIDTHS", (8, 4, 2)),
            patch.object(sync, "play_chunk", advance),
        ):
            root = Path(d)
            stats, rows = sync.collect(root, 2, None, root)
            ep = np.load(root / "episodes.npy")
        self.assertEqual(widths, [8, 4, 2])
        self.assertEqual(stats["decisions"], lengths.sum())
        np.testing.assert_array_equal(ep[:, 1], lengths)
        np.testing.assert_array_equal(ep[:, 2], lengths)
        np.testing.assert_array_equal(ep[:, 4:6], np.ones((8, 2)))
        np.testing.assert_array_equal(rows[:, 0], np.repeat(np.arange(8), lengths))
        np.testing.assert_array_equal(rows[:, 32], np.repeat(lengths, lengths))

    def test_frozen_play_matches_reference(self):
        from . import network, rollout

        w = network.initialize(5)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sync, "GAMES", 4),
            patch.object(sync, "WIDTHS", (4,)),
            patch.object(v1, "SIMULATIONS", 2),
        ):
            root = Path(tmp)
            with patch.object(sync, "play_chunk", jax.jit(sync.play_chunk.__wrapped__)):
                stats, rows = sync.collect(root, 1, w, root)
            ref = dict(rollout.episodes(w, 0.995, line_online.SEED, 4, 4, 2, 8, True))
            np.testing.assert_array_equal(
                rows, np.concatenate([ref[k] for k in sorted(ref)])
            )
            self.assertEqual(
                stats["crowded"],
                sum(
                    int(len(x) <= 50 or (x[50, :16] == 0).sum() <= 1)
                    for x in ref.values()
                ),
            )

    def test_exact_optimizer_and_resume(self):
        tiny = {"depth": 1, "width": 4, "line_hidden": 8}
        state = scale.initial(line_model.initialize(2, **tiny))
        state = (*state[:-1], np.int32(line_online.AGE))
        rows = np.zeros((7, 34), dtype="f")
        rows[:, 0] = np.arange(7)
        rows[:, 26] = 1
        rows[:, 30:] = [6, 12, 81, 30]

        def step(s, order):
            idx = np.array(order, dtype=np.int32)
            return scale.block(
                s,
                rows[:, :16].astype("u1"),
                rows[:, 16:],
                jax.random.key(42),
                batch=idx.shape[1],
                steps=len(idx),
                indices=idx,
                score_weight=0.25,
                bf16=True,
                online=True,
                initial_age=line_online.AGE,
                lr_scale=4.0,
            )

        # Changing the number of padded slots must not change the effective loss.
        a, x = step(state, [[2, 1, 4, -1], [-1] * 4])
        _b, y = step(state, [[2, 1, 4]])
        self.assertEqual(int(a[-1]), line_online.AGE + 1)
        np.testing.assert_allclose(x[0], y[0], rtol=1e-4, atol=1e-5)
        for part in (0, 1, 2, 3):
            self.assertTrue(
                any(
                    np.any(u != v)
                    for u, v in zip(
                        jax.tree.leaves(a[part]),
                        jax.tree.leaves(state[part]),
                        strict=True,
                    )
                )
            )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(line_online, "MODEL", tiny),
            patch.object(scale, "BATCH", 4),
            patch.object(sync, "BLOCK", 3),
            patch.object(
                v1,
                "packed",
                return_value=(7, rows, (rows[:, :16].astype("u1"), rows[:, 16:])),
            ),
            patch.object(sync.metrics, "losses", return_value={"total": 1.0}),
        ):
            root = Path(tmp)
            progress = {}
            for g in (0, 1):
                row = {"started": time.time(), "validation": {"mean_score": 1.0}}
                if g:
                    state, _, curve, _ = sync.fit(root, g, state, rows, rows)
                    self.assertEqual([x["updates"] for x in curve], [2, 4])
                    row["self_play"] = {"games": sync.GAMES, "positions": 7}
                v1.checkpoint(root, g, v1.stage(root), state, None, row, progress)
            self.assertEqual(progress["steps"], line_online.AGE + 4)
            self.assertFalse(list(root.rglob("*.zst")))
            status, resumed = sync.restore(root, None)
            self.assertEqual(status, progress)
            for x, y in zip(
                jax.tree.leaves(state), jax.tree.leaves(resumed), strict=True
            ):
                np.testing.assert_array_equal(x, y)
