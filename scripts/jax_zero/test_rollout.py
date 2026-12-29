import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import game, network, rollout


class RolloutTest(unittest.TestCase):
    def test_stream_and_replay(self):
        weights = network.initialize(5)
        games = list(rollout.episodes(weights, 0.98, 38, 6, 3, 2, 24, True))
        self.assertEqual(sorted(i for i, _ in games), list(range(38, 44)))
        for _, rows in games:
            self.assertEqual(rows.shape[1], 34)
            np.testing.assert_array_equal(rows[:, 31], np.arange(len(rows), 0, -1))
            np.testing.assert_allclose(rows[:, 26:30].sum(1), 1)
            self.assertTrue((rows[:, 26:30][rows[:, 22:26] < 0] == 0).all())
            points = game.POINTS[rows[:, :16].astype(int)].sum(1)
            gains = np.diff(points, append=rows[-1, 32])
            np.testing.assert_allclose(
                rows[:, 33], gains + 0.98 * np.r_[rows[1:, 33], 0], rtol=1e-6
            )

    def test_no_host_transfers(self):
        stream = rollout.start(jnp.uint32(42), 4)
        weights = network.initialize(4)
        compiled = rollout.chunk.lower(stream, weights, 16, 0.98, False, 3, True)
        for forbidden in (
            "xla_python_cpu_callback",
            "xla_python_gpu_callback",
            "host_callback",
        ):
            self.assertNotIn(forbidden, compiled.as_text())
        run = compiled.compile()
        gamma = jnp.asarray(0.98)
        with jax.transfer_guard("disallow"):
            final, events = jax.block_until_ready(run(stream, weights, gamma))
        self.assertEqual(events.rows.shape, (3, 4, 30))
        np.testing.assert_array_equal(final.states.moves, 3)
