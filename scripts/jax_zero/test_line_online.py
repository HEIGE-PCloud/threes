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
