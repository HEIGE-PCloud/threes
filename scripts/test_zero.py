# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Check model stability, augmentation, checkpoint metadata and the Rust bridge."""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
import zero


class ZeroTests(unittest.TestCase):
    def test_transforms_map_swipes_and_tiles_together(self):
        perms = zero.symmetries()
        self.assertEqual(len(np.unique(perms, axis=0)), 8)
        for p in perms:
            np.testing.assert_array_equal(p[22:26] - 22, p[26:30] - 26)
            np.testing.assert_array_equal(p[16:22], np.arange(16, 22))
            for dst, src in enumerate(p[22:26] - 22):
                step = [-4, 4, -1, 1]
                self.assertEqual(p[5 + step[dst]] - p[5], step[src])

    def test_mask_and_scale(self):
        x = np.zeros((3, 26), np.float32)
        x[:, 22:] = [[0, -10, -1000, -1000], [-1000, 0, -1000, -1000], [0, 0, 0, 0]]
        prior = zero.prior_logits(mx.array(x), mx.array(True))
        np.testing.assert_allclose(np.asarray(prior)[0], [1, -1, -1000, -1000])
        model = zero.initialize(0, width=32, blocks=1, normalize=True)
        y = np.asarray(zero.predict(model.weights, mx.array(x), mx.array(True)))
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_allclose(y[:, :4].sum(1), 1, rtol=1e-5)
        np.testing.assert_array_equal(y[1, :4], [0, 1, 0, 0])
        self.assertTrue(((y[:, 4] >= 0) & (y[:, 4] <= 1)).all())

    def test_residual_add_stays_in_full_precision(self):
        # Each term is representable in fp16 but their sum is not.
        model = zero.initialize(7, width=32, blocks=1)
        w = model.weights
        w[1] = mx.full((32,), 50000.0)
        w[5] = mx.arange(32).astype(mx.float32) * 1000.0
        output = zero.predict(w, mx.zeros((8, 26)), mx.array(False))
        self.assertTrue(np.isfinite(np.asarray(output)).all())

    def test_search_train_save_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model = zero.initialize(12, width=32, blocks=1, normalize=True)
            path = directory / "games.bin"
            report = zero.play(model, path, 420, 8, 4, 4, practice=2, explore=True)
            self.assertEqual(report["games"], 8)
            rows = zero.read(path)
            np.testing.assert_allclose(rows[:, 26:30].sum(1), 1)
            self.assertTrue((rows[:, 26:30][rows[:, 22:26] == -1000] == 0).all())
            trained = zero.fit(model, [(path, 1.0)], 2, 51, 0.0005, batch=32)
            checkpoint = directory / "model.npz"
            zero.save(trained, checkpoint)
            restored = zero.load(checkpoint)
            self.assertTrue(restored.normalize)
            self.assertFalse(
                np.array_equal(
                    np.asarray(model.weights[0]), np.asarray(restored.weights[0])
                )
            )
            for a, b in zip(trained.weights, restored.weights):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


if __name__ == "__main__":
    unittest.main()
