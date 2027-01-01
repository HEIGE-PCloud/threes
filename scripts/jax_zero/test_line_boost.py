import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import learn, line_model, network, v1_eval
from . import line_boost as boost
from .test_line_gain import tiny
from .test_line_model import examples


class CorrectionTest(unittest.TestCase):
    def test_symmetries_and_frozen_logits(self):
        net = line_model.mixed(tiny())
        perms = learn.permutations()
        rows = jnp.asarray(examples()[:2, perms].reshape(-1, 34))
        h, logits = boost.features(net, rows)
        np.testing.assert_array_equal(logits, network.forward(net, rows)[0])
        for x in (h, boost.raw_features(rows)):
            x = np.asarray(x).reshape(2, 8, 4, -1)
            np.testing.assert_allclose(x, x[:, 0, perms[:, 22:26] - 22], atol=1e-5)
        zero = boost.mlp_init(160)
        p = boost.corrected(net, zero, rows, "mlp")
        np.testing.assert_allclose(p, network.predict(net, rows)[0], atol=1e-6)
        np.testing.assert_array_equal(p[rows[:, 22:26] < 0], 0)

    def test_derivatives(self):
        z = np.array([[1, 2, -1e6, 3], [5, 3, 2, 1]], "f")
        q = np.array([[0.1, 0.2, 0, 0.7], [0.5, 0.4, 0.05, 0.05]], "f")
        delta = np.arange(8, dtype="f") * 0.1
        grad, hess = boost.derivatives(z, q, delta)
        expected = jax.grad(
            lambda d: -(q * jax.nn.log_softmax(z + d.reshape(2, 4))).sum()
        )(delta)
        np.testing.assert_allclose(grad, expected, atol=1e-6)
        self.assertEqual(hess[2], 0)
        self.assertTrue((hess >= 0).all())

    def test_mlp_learns(self):
        w = boost.mlp_init(8)
        zero = jax.tree.map(np.zeros_like, w)
        x = np.random.default_rng(41).normal(size=(64, 4, 8)).astype("f")
        train = jax.device_put((x, np.zeros((64, 4), "f"), jax.nn.softmax(x[:, :, 0])))
        state, loss = boost.block((w, zero, zero, 0), train, steps=64, batch=32)
        self.assertLess(float(boost.objective(state[0], *train)), float(loss[0]))

    def test_zero_residual_greedy_parity(self):
        w = line_model.mixed(tiny())
        expected = v1_eval.play(w, 0, 8, lambda *_: None, seed=420)
        actual = boost.play(
            w, boost.mlp_init(160), "mlp", 420, 8, lambda *args, **kw: None
        )
        np.testing.assert_array_equal(actual, expected)

    def test_native_forest_parity(self):
        try:
            import lightgbm
        except ImportError:
            self.skipTest("optional LightGBM package")
        from .line_boost_trial import fit_tree

        rng = np.random.default_rng(42)
        x = rng.normal(size=(2048, 4, 10)).astype("f")
        base = rng.normal(size=(2048, 4)).astype("f")
        q = np.asarray(jax.nn.softmax(base + x[:, :, 2]))
        train = (x[:1536], base[:1536], q[:1536])
        dev = (x[1536:], base[1536:], q[1536:])
        model = fit_tree(
            lightgbm, train, dev, lambda *a, **k: None, rounds=12, threads=2
        )
        f = boost.compile_forest(model)
        d = jax.jit(boost.forest)(f, dev[0])
        pred = model.predict(dev[0].reshape(-1, 10), raw_score=True, num_threads=2)
        np.testing.assert_allclose(d.ravel(), pred, atol=2e-5)
        self.assertGreater(np.std(pred), 0.01)
