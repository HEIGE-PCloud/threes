import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from . import (
    line_actor,
    v1,
    v1_metrics,
    v1_stream,
)
from . import line_train as line
from . import scale_trial as scale


class SwipeRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_rates(self):
        self.assertAlmostEqual(float(scale.rate(96000)), 0.000016, places=10)
        for steps in (1, 48000, 4800000):
            rate = scale.online_rate(line.AGE + steps, line.AGE) * line.LR_SCALE
            self.assertAlmostEqual(
                float(rate), 0.000128 / (1 + steps / 4800000) ** 0.5, places=10
            )

    @unittest.skipUnless(shutil.which("zstd"), "requires zstd")
    def test_roundtrip(self):
        line_actor.prepare(self.root, variant="base")
        with patch.object(v1, "BATCH", 8):
            _, state, a = line.restore(self.root)
            state = (*state[:-1], np.int32(line.AGE))
            for _ in range(80):
                a.advance(line_actor.model(state[3]), 0, 4, 8)
                if a.ready:
                    break
            self.assertTrue(a.ready)
            rows = a.ready[0].rows

            def step(s):
                return scale.block(
                    s,
                    rows[:, :16].astype("u1"),
                    rows[:, 16:],
                    jax.random.key(line.FIT_SEED),
                    batch=16,
                    steps=2,
                    bf16=True,
                    online=True,
                    score_weight=line.WEIGHT,
                    initial_age=line.AGE,
                    lr_scale=line.LR_SCALE,
                )

            state, stats = step(state)
            self.assertAlmostEqual(float(stats[0, 2]), 0.000128, places=9)
            state = (*state[:-1], np.int32(line.AGE))
            v1.checkpoint(
                self.root,
                0,
                v1.stage(self.root),
                state,
                a,
                {"started": time.time(), "validation": {"mean_score": 1}},
                {},
            )
            progress, copy, b = line.restore(self.root)
            self.assertEqual(progress["steps"], line.AGE)
            for games, s in [(a, state), (b, copy)]:
                games.advance(line_actor.model(s[3]), 1, 4, 8)
            for l, r in [
                (step(state), step(copy)),
                ((a.stream, list(a.ready)), (b.stream, list(b.ready))),
            ]:
                for x, y in zip(jax.tree.leaves(l), jax.tree.leaves(r), strict=True):
                    np.testing.assert_array_equal(x, y)
            samples = np.resize(rows, (1024, 34))
            d = v1_metrics.losses(state[3], samples, line.WEIGHT)
            self.assertAlmostEqual(
                d["total"],
                float(scale.weighted_loss(state[3], samples, 0.25)),
                places=5,
            )
            (self.root / "gen-0000/stream.zst").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                line.restore(self.root)

    @unittest.skipUnless(shutil.which("zstd"), "requires zstd")
    def test_replay(self):
        rows = np.zeros((20, 34), "f")
        rows[:, 0] = np.arange(20) % 16
        data = (
            (rows[:, :16].astype("u1"), rows[:, 16:]),
            {49 + i: i for i in range(21)},
            np.ones((1, 34), "f"),
        )
        path = v1.folder(self.root, 1)
        path.mkdir()
        ep = np.array([[line.PLAY_SEED + i, 1, 50, 6, 0, 0, i] for i in range(2)])
        np.save(path / "episodes.npy", ep)
        new = np.zeros((1, 34), "f")
        new[:, 26] = 1
        new[:, 30:33] = [6, 1, 50]
        held = new.copy()
        held[:, 1] = 7
        with v1_stream.compressed(path / "replay.zst", True) as f:
            v1_stream.put(f, new, held)
        v1.save(path / "hashes.json", {p.name: v1.digest(p) for p in path.iterdir()})
        with (
            patch.object(line.line_bootstrap, "load", return_value=data),
            patch.object(v1, "GAMES", 1),
            patch.object(v1, "HOLD", 1),
            patch.object(v1_metrics, "SIZE", 1),
        ):
            p, h, fixed = line.window(self.root, None, 1)
            np.testing.assert_array_equal(
                np.concatenate(p), np.concatenate([rows[1:], new])
            )
            np.testing.assert_array_equal(h[0], held)
            np.testing.assert_array_equal(fixed, data[-1])

    def test_retention(self):
        path = v1.folder(self.root, 1)
        path.mkdir()
        stream = path / "stream.zst"
        stream.touch()
        line.prune(self.root, 5)
        self.assertTrue(stream.exists())
        v1.save(self.root / "backup.json", {"full": 1})
        line.prune(self.root, 5)
        self.assertTrue(stream.exists())
        v1.save(self.root / "backup.json", {"full": 2})
        line.prune(self.root, 5)
        self.assertFalse(stream.exists())
