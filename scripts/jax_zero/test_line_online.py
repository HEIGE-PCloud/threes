import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import line_actor, line_million, line_online, v1, v1_metrics


class OnlineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_v4_keeps_history_and_reduces_only_future_updates(self):
        config = line_online.v4_settings("revision")
        v2 = line_online.settings("revision")
        self.assertEqual(
            {k for k in v2 if config[k] != v2[k]}, {"architecture", "steps"}
        )
        args = config["steps"], config["switch_after"]
        self.assertEqual(v1.optimizer_age(line_online.AGE, 20, *args), 1344000)
        self.assertEqual(v1.optimizer_age(line_online.AGE, 21, *args), 1356000)
        self.assertEqual(v1.optimizer_age(line_online.AGE, 22, *args), 1368000)
        with self.assertRaisesRegex(ValueError, "Gen 20"):
            line_online.restore(self.root, None, config)

    def test_v4_fit_preserves_learning_rate_origin(self):
        def update(state, *args, **kwargs):
            self.assertEqual(kwargs["initial_age"], 384000)
            return (*state[:-1], state[-1] + 1000), np.zeros((1000, 3))

        with (
            patch.object(v1, "packed", return_value=(8, None, (None, None))),
            patch.object(v1.scale, "block", side_effect=update) as block,
            patch.object(v1_metrics, "losses", return_value={"total": 1.0}),
            patch.object(v1, "live"),
        ):
            state, curve, *_ = v1.fit(
                self.root,
                21,
                (None, None, None, None, 1344000),
                [],
                [],
                initial_age=384000,
                steps=12000,
                switch_after=20,
            )
        self.assertEqual(
            (block.call_count, curve[-1]["updates"], state[-1]), (12, 12000, 1356000)
        )

    def test_online_actor(self):
        config = line_online.settings("revision")
        line_actor.prepare(self.root, variant="base", passes=6)
        self.assertEqual(config["actor"], v1.read(self.root / "actor.json"))
        self.assertEqual(line_actor.prepare(self.root, passes=6), "baseline")
        with self.assertRaises(ValueError):
            line_actor.prepare(self.root, passes=3)
        self.assertEqual(config["initial_age"], line_million.STEPS[-1])
        self.assertEqual(config["window"], 30)

    def test_initial_is_validation_only(self):
        weights = object()
        state = (None, None, None, weights, 384000)
        fixed = np.ones((2, 34))
        pools = [np.zeros((2, 34)), np.ones((3, 34)) * 2]
        with (
            patch.object(v1_metrics, "SIZE", 5),
            patch.object(v1, "validate", return_value=({}, {})) as validate,
            patch.object(v1, "checkpoint") as checkpoint,
            patch.object(v1, "fit", side_effect=AssertionError),
        ):
            line_online.publish_initial(self.root, state, None, pools, fixed, {})
        self.assertIs(validate.call_args.args[2], state)
        self.assertIs(checkpoint.call_args.args[3], state)
        row = checkpoint.call_args.args[5]
        self.assertEqual(
            (row["updates"], row["replay_rows"], row["online_fraction"]), (0, 5, 0)
        )
        self.assertEqual(validate.call_args.args[3].sum(), 3 * 34 * 2)

    def test_rebuild_window_after_restart(self):
        old = [np.array([[i]], dtype="f") for i in range(30)]
        hold = [a + 100 for a in old]
        new = np.array([[30]], dtype="f")
        path = v1.folder(self.root, 1)
        path.mkdir()
        v1.save(path / "hashes.json", {})
        from contextlib import nullcontext

        with (
            patch.object(line_million, "groups", return_value=(old, hold)),
            patch.object(line_online.line_bootstrap, "FILES", ()),
            patch.object(line_online.streams, "compressed", return_value=nullcontext()),
            patch.object(line_online.streams, "get", side_effect=[new, new + 100]),
            patch.object(line_online.line_train, "check_group"),
            patch.object(v1_metrics, "SIZE", 30),
        ):
            pools, held, fixed = line_online.window(self.root, None, 1)
        np.testing.assert_array_equal(np.concatenate(pools).ravel(), np.arange(1, 31))
        np.testing.assert_array_equal(np.concatenate(held).ravel(), np.arange(101, 131))
        np.testing.assert_array_equal(np.sort(fixed.ravel()), np.arange(100, 130))
