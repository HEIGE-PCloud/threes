import io
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import attention, fast_tree, network, rollout, v1, v1_stream


class EfficiencyRunTest(unittest.TestCase):
    def test_baseline_and_mixed_settings(self):
        args = v1.parse_args(["run", "src", "init", "--commit", "test"])
        self.assertEqual(
            v1.self_play_settings(args.inference, args.tree), {"simulations": 256}
        )
        self.assertEqual(
            v1.self_play_settings("exact", "compact"),
            {"inference": "exact", "tree": "compact", "simulations": 256},
        )
        for mode in rollout.MIXED_TREES:
            self.assertEqual(
                v1.self_play_settings("baseline", mode),
                {
                    "tree": mode,
                    "simulations": 112,
                    "full_simulations": 256,
                    "fast_simulations": 64,
                    "full_lanes": 2048,
                    "policy_labels": "all",
                },
            )

    def test_resume_requires_identical_options(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(jax, "default_backend", return_value="gpu"),
            patch.object(v1, "restore", side_effect=StopIteration) as restore,
        ):
            argv = [d, "src", "init", "--commit", "test"]
            options = ["--tree", "adaptive", "--inference", "exact"]
            for _ in range(2):
                with self.assertRaises(StopIteration):
                    v1.run(v1.parse_args(argv + options))
            cfg = Path(d) / "settings.json"
            before = cfg.read_bytes()
            for changed in (
                [],
                options[:2],
                options[2:],
                ["--tree", "random", *options[2:]],
            ):
                with self.assertRaisesRegex(ValueError, "settings mismatch"):
                    v1.run(v1.parse_args(argv + changed))
            self.assertEqual(before, cfg.read_bytes())
            self.assertEqual(restore.call_count, 2)

    def test_fixed_tree_routing(self):
        with patch.object(fast_tree, "search") as run:
            run.return_value.action = jnp.arange(4)
            for name in fast_tree.VARIANTS:
                _, mask = rollout.policy(None, None, None, 256, 0.995, True, name)
                run.assert_called_with(None, None, None, 256, 0.995, True, name)
                np.testing.assert_array_equal(mask, np.ones(4, bool))

    def test_mixed_collection_and_stream_resume(self):
        # Force all four lanes to finish on tick 1, including the three with
        # short searches. The following seven ticks must survive a stream save.
        stream = v1_stream.Games(12000, 4)
        win = jnp.array([14, 14] + [0] * 14)
        states = stream.stream.states
        stream.stream = stream.stream._replace(
            states=states._replace(board=states.board.at[:].set(win))
        )
        model = attention.mixed(attention.initialize(402, "transformer-268k"))
        with (
            tempfile.TemporaryDirectory() as d,
            patch.multiple(v1, BATCH=4, GAMES=3, HOLD=1, SIMULATIONS=8),
            patch.object(rollout, "FAST_SIMULATIONS", 4),
            patch.object(
                v1_stream, "compressed", return_value=nullcontext(io.BytesIO())
            ),
            patch.object(stream, "advance", wraps=stream.advance) as advance,
        ):
            info, train, hold = v1.collect(
                Path(d), 1, stream, model, Path(d), inference="exact", tree="adaptive"
            )
            wrapped = advance.call_args.args[0]
            self.assertIsInstance(wrapped, network.Inference)
            self.assertIs(wrapped.weights, model)
            self.assertEqual(wrapped.variant, "exact")
            self.assertEqual(info["simulations"], 5)
            self.assertEqual(info["policy_labels"], "all")
            self.assertEqual((train.shape, hold.shape), ((3, 34), (1, 34)))
            np.testing.assert_array_equal(np.vstack((train, hold))[:, 28], 1)

            f = io.BytesIO()
            stream.write(f)
            f.seek(0)
            restored = v1_stream.Games.read(f)
            for actor in (stream, restored):
                actor.advance(wrapped, 1, simulations=8, tree="adaptive")
            for x, y in zip(
                jax.tree.leaves(stream.stream),
                jax.tree.leaves(restored.stream),
                strict=True,
            ):
                np.testing.assert_array_equal(x, y)
