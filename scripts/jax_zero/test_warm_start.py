"""Changing CNN size and return horizon without touching source games."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import __main__ as cli
from . import game, learn, network, search


def replay():
    rows = np.zeros((4, 34), dtype="f")
    rows[:, 0] = [3, 4, 5, 3]
    rows[:, 26] = 1
    rows[:, 30] = [5, 5, 5, 4]
    rows[:, 31] = [3, 2, 1, 1]
    rows[:, 32] = [30, 30, 30, 9]
    rows[:, 33] = -1
    return rows


class WarmStartTest(unittest.TestCase):
    def test_relabel_across_games(self):
        rows = replay()
        for gamma in (0.0, 0.995, 1.0):
            out = learn.relabel(rows, 2, gamma)
            np.testing.assert_array_equal(out[:, :33], rows[:, :33])
            np.testing.assert_allclose(
                out[:, 33],
                [6 + gamma * (18 + gamma * 3), 18 + gamma * 3, 3, 6],
                rtol=1e-6,
            )
        np.testing.assert_array_equal(rows[:, 33], -1)
        with self.assertRaises(ValueError):
            learn.relabel(rows, 1, 0.995)
        rows[0, 31] = 4
        with self.assertRaises(ValueError):
            learn.relabel(rows, 2, 0.995)

    def test_warm_start_checkpoint_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            dst = Path(tmp) / "output"
            dst.mkdir()
            gen = src / "gen-0005"
            gen.mkdir(parents=True)
            cli.write(src / "progress.json", {"latest": 5})
            cli.write(gen / "metrics.json", {"self_play": {"games": 2}})
            original = learn.HEADER + replay().tobytes()
            (gen / "self.bin").write_bytes(original)
            args = SimpleNamespace(
                warm_start_replay=src,
                output=dst,
                seed=7,
                train_batch=4,
                warm_start_steps=2,
            )
            w = network.initialize(0, "cnn-134k")
            self.assertEqual(sum(x.size for x in w), 2 * 67078)
            window = learn.Window(2)
            new = cli.warm_start(args, w, 0.995, window)
            loaded, gamma = network.load(dst / "warm-start" / "model.npz")
            self.assertEqual(gamma, 0.995)
            self.assertEqual(network.architecture_of(loaded), "cnn-134k")
            self.assertFalse(np.array_equal(w[-1], new[-1]))
            for a, b in zip(loaded, new):
                np.testing.assert_array_equal(a, b)
            self.assertEqual((gen / "self.bin").read_bytes(), original)
            np.testing.assert_array_equal(
                window.pools[0][0], learn.relabel(replay(), 2, 0.995)
            )
            metrics = json.loads((dst / "warm-start" / "metrics.json").read_text())
            self.assertEqual(metrics["last_generation"], 5)

    def test_policy_only_uses_network_even_with_immediate_win(self):
        keys = jax.random.split(jax.random.key(7), 1)
        states = jax.vmap(game.opening)(keys)
        states = states._replace(board=jnp.array([[14, 14] + [0] * 14]))
        # Up is illegal. Left wins, but this policy prefers down.
        w = network.initialize(9, "cnn-134k")
        w = (*w[:-1], w[-1].at[:4].set(jnp.array([100.0, 20.0, -10.0, -10.0])))
        with patch.object(search, "Tree", side_effect=AssertionError):
            result = search.search(w, states, keys, 0, gamma=0.995)
        self.assertEqual(int(result.action[0]), 1)
        np.testing.assert_array_equal(result.visits, 0)
        self.assertEqual(float(result.policy[0, 0]), 0)
