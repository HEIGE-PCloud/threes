import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from . import architecture_trial as trial
from . import attention, scale_trial, v1, v1_stream


class ResumeTest(unittest.TestCase):
    def test_milestones_go_directly_to_self_play(self):
        for g in (50, 100, 200):
            with (
                self.subTest(g=g),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(jax, "default_backend", return_value="gpu"),
                patch.object(v1, "restore", return_value=({"latest": g}, [None] * 4, None)),
                patch.object(v1, "replay", return_value=([], [])),
                patch.object(v1.metrics, "fixed"),
                patch.object(v1.metrics, "audit"),
                patch.object(v1.shutil, "disk_usage", return_value=SimpleNamespace(free=2**34)),
                patch.object(attention, "mixed"),
                patch.object(v1.ev, "run") as benchmark,
                patch.object(v1, "collect", side_effect=StopIteration) as collect,
            ):
                root = Path(tmp)
                args = SimpleNamespace(run=root, source=root, initial=None, commit="test")
                with self.assertRaises(StopIteration):
                    v1.run(args)
                benchmark.assert_not_called()
                self.assertEqual(collect.call_args.args[1], g + 1)

    def test_stream_and_optimizer_resume(self):
        state = scale_trial.initial(trial.init("transformer-268k", 4))[:-1] + (
            np.int32(432000),
        )
        model = attention.mixed(state[3])
        a = v1_stream.Games(920000000, 8)
        for _ in range(100):
            a.advance(model, 0, 2, 16)
            if a.ready:
                break
        self.assertTrue(a.ready)
        f = io.BytesIO()
        a.write(f)
        f.seek(0)
        b = v1_stream.Games.read(f)
        for obj in (a, b):
            for _ in range(8):
                obj.advance(model, 1, 2, 16)
        self.assertEqual(len(a.ready), len(b.ready))
        self.assertTrue(
            any(ep.first_version == 0 and ep.last_version == 1 for ep in a.ready)
        )
        for x, y in zip(
            jax.tree.leaves((a.stream, list(a.ready))),
            jax.tree.leaves((b.stream, list(b.ready))),
            strict=True,
        ):
            np.testing.assert_array_equal(x, y)
        rows = a.ready[0].rows
        n = len(rows)
        padded = np.pad(rows, ((0, 512), (0, 0)), constant_values=np.nan)

        def fit(s, steps):
            return scale_trial.block(
                s,
                np.nan_to_num(padded[:, :16]).astype("u1"),
                padded[:, 16:],
                jax.random.key(0),
                batch=32,
                steps=steps,
                online=True,
                bf16=True,
                valid_rows=n,
            )[0]

        both = fit(fit(state, 2), 2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "state.npz"
            trial.save(p, fit(state, 2))
            split = fit(trial.restore(p, state), 2)
        for x, y in zip(jax.tree.leaves(both), jax.tree.leaves(split), strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertLess(
            float(scale_trial.online_rate(480000)),
            float(scale_trial.online_rate(432000)),
        )

    def test_compressed(self):
        import shutil

        if not shutil.which("zstd"):
            self.skipTest("GPU host uses zstd")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sample.zst"
            a = np.arange(2000000, dtype="f")
            with v1_stream.compressed(p, True) as f:
                v1_stream.put(f, a, 2)
            with v1_stream.compressed(p, False) as f:
                np.testing.assert_array_equal(a, v1_stream.get(f))
                self.assertEqual(int(v1_stream.get(f)), 2)

    def test_online_checkpoint(self):
        import shutil
        import tempfile
        import time
        from pathlib import Path

        from . import v1

        if not shutil.which("zstd"):
            self.skipTest("zstd required for checkpoint")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = v1.stage(root)
            state = scale_trial.initial(trial.init("transformer-268k", 402))[:-1] + (
                np.int32(432000),
            )
            a = v1_stream.Games(750000000, 4)
            a.advance(attention.mixed(state[3]), 0, 2, 16)
            v1.checkpoint(
                root,
                0,
                out,
                state,
                a,
                {"started": time.time(), "validation": {"mean_score": 123}},
                {},
            )
            p, loaded, b = v1.restore(root, None)
            self.assertEqual(p["latest"], 0)
            for x, y in zip(
                jax.tree.leaves((a.stream, state)),
                jax.tree.leaves((b.stream, loaded)),
                strict=True,
            ):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(b.history.tick, 16)

    def test_repeated_embeddings(self):
        import jax.numpy as jnp

        table = jnp.arange(28, dtype=jnp.float32).reshape(7, 4)
        ix = jnp.asarray([[1, 3, 1], [2, 1, 1]])
        np.testing.assert_array_equal(attention.lookup(table, ix), table[ix])
        grad = jax.grad(lambda x: attention.lookup(x, ix).sum())(table)
        np.testing.assert_array_equal(grad[:, 0], [0, 4, 1, 1, 0, 0, 0])
