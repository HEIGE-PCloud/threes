import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np

from . import architecture_trial, line_model, line_online, network, rollout, v1
from . import line_benchmark as bench


class BenchmarkTest(unittest.TestCase):
    def test_checkpoint_objective_and_integrity(self):
        for config in (
            line_online.v7_settings("a"),
            line_online.v8_settings("b"),
            line_online.v9_settings("c"),
        ):
            with TemporaryDirectory() as d:
                root = Path(d)
                folder = v1.folder(root, 12)
                folder.mkdir()
                path = folder / "model.npz"
                architecture_trial.save(
                    path, line_model.initialize(5, **config["model"])
                )
                v1.save(folder / "hashes.json", {"model.npz": v1.digest(path)})
                model = bench.load_actor(root, 12, config)
                self.assertEqual(network.discount(model), config["discount"])
                with self.assertRaises(ValueError):
                    bench.load_actor(root, 12, config | {"discount": 0.9})
                path.write_bytes(b"incomplete")
                with self.assertRaises(ValueError):
                    bench.load_actor(root, 12, config)

    def test_first_terminal_and_padding(self):
        ids = np.tile([1, 2, 3], (bench.CHUNK, 1))
        rank = np.full_like(ids, 11)
        rank[1:, 0] = 14
        rank[2:, 0] = 15
        rank[2:, 1] = 13
        rows = np.zeros((*ids.shape, 30))
        rows[:, :, 26] = 1
        events = rollout.Step(ids, rows, rank * 10, rank, rank == 15)
        g = np.zeros((2, 4), int)
        g[:, 0] = [1, 2]
        f = np.zeros((2, 4), int)
        lanes = np.array([0, 1, -1])
        bench.consume(g, f, lanes, events, 0)
        np.testing.assert_array_equal(g, [[1, 3, 150, 15], [2, 0, 0, 0]])
        np.testing.assert_array_equal(f, [[2, 2, 2, 3], [3, 3, 0, 0]])
        np.testing.assert_array_equal(lanes, [-1, 1, -1])
        bench.consume(g, f, lanes, events, bench.CHUNK)
        np.testing.assert_array_equal(f[1], [3, 3, 0, 0])

    def test_chunk_matches_standard_roller_and_restores(self):
        stream = rollout.start(np.uint32(1900), 2)
        w = network.initialize(5)
        s, events = jax.device_get(bench.play(stream, w, 4))
        _, ref = jax.device_get(
            rollout.chunk(stream, w, 4, 0.995, False, bench.CHUNK, True)
        )
        for x, y in zip(events, ref, strict=True):
            np.testing.assert_array_equal(x, y)
        with TemporaryDirectory() as d:
            f = Path(d) / "part.npz"
            lanes = np.arange(2)
            bench.save_chunk(f, s, lanes, events)
            restored = bench.load_chunk(f, lanes)
            for x, y in zip(
                jax.tree.leaves((s, events)), jax.tree.leaves(restored), strict=True
            ):
                np.testing.assert_array_equal(x, y)
