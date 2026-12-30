import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import attention, network
from . import scale_trial as scale


class ScaleTest(unittest.TestCase):
    def test_dimensions(self):
        counts = [
            sum(w.size for w in jax.tree.leaves(trial.init(k, 1))) for k in scale.MODELS
        ]
        self.assertEqual(counts, [134156, 268201, 268126, 268126])

    def test_schedule(self):
        rates = np.asarray(scale.rate(jnp.arange(1, 24001)))
        self.assertTrue((np.diff(rates[:2000]) >= 0).all())
        self.assertTrue((np.diff(rates[1999:]) <= 0).all())
        np.testing.assert_allclose(rates[[1999, -1]], [4e-4, 8e-5], rtol=1e-6)

    def test_extension(self):
        steps = jnp.arange(24000, 96001)
        lr = np.asarray(scale.rate(steps))
        np.testing.assert_allclose(
            lr[[0, 24000, -1]], [8e-5, 6.4e-5, 1.6e-5], rtol=1e-6
        )
        self.assertLess(np.max(np.diff(lr)), 1e-10)

    def test_bf16_only_for_compute(self):
        for name in ("hybrid-268k", "transformer-268k"):
            w = trial.init(name, 1)
            mp = attention.mixed(w)
            self.assertEqual(mp["blocks"][0]["qkv"][0].dtype, jnp.bfloat16)
            self.assertEqual(w["blocks"][0]["qkv"][0].dtype, jnp.float32)
            rows = jnp.zeros((8, 34)).at[:, 26:30].set(0.25)
            expected = jax.eval_shape(network.predict, mp, rows[:, :26])
            for arr in expected:
                self.assertEqual(arr.dtype, jnp.float32)

            def one(state, rows=rows):
                return scale.block(
                    state,
                    rows[:, :16].astype("uint8"),
                    rows[:, 16:],
                    jax.random.key(0),
                    batch=8,
                    steps=1,
                    bf16=True,
                )

            updated, stats = jax.eval_shape(one, scale.initial(w))
            for arr in jax.tree.leaves(updated[:-1]):
                self.assertEqual(arr.dtype, jnp.float32)
            self.assertEqual(stats.dtype, jnp.float32)

    def test_state_crosses_cycle(self):
        # A single call and two blocks must consume the same random stream and
        # retain raw weights, both moments, EMA and bias-correction age.
        rows = np.zeros((16, 34), dtype="f")
        rows[:, :16] = np.arange(16)[:, None] % 4
        rows[:, 26:30] = 0.25
        rows[:, 30:] = [9, 30, 10000, 300]
        args = (
            jnp.asarray(rows[:, :16], dtype="uint8"),
            jnp.asarray(rows[:, 16:]),
            jax.random.key(10),
        )
        state = scale.initial(trial.init("cnn-134k", 1))[:-1] + (jnp.int32(23998),)
        single, stats = scale.block(state, *args, batch=16, steps=4)
        split, left = scale.block(state, *args, batch=16, steps=2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.npz"
            trial.save(path, split)
            split = trial.restore(path, scale.initial(trial.init("cnn-134k", 2)))
        split, right = scale.block(split, *args, batch=16, steps=2)
        self.assertEqual(int(split[-1]), 24002)
        np.testing.assert_allclose(stats, np.concatenate([left, right]), rtol=1e-5)
        for x, y in zip(jax.tree.leaves(single), jax.tree.leaves(split), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-6)
