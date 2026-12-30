import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from . import line_model
from . import line_replay_trial as replay
from . import line_speed as speed


class SpeedTest(unittest.TestCase):
    def test_parameter_counts(self):
        w = line_model.initialize(35)
        for x, y in zip(
            jax.tree.leaves(w),
            jax.tree.leaves(line_model.initialize(35, depth=3)),
            strict=True,
        ):
            np.testing.assert_array_equal(x, y)
        for name, depth in replay.DEPTH.items():
            self.assertEqual(replay.window(name, 96000), (25, 44))
            self.assertEqual(replay.score_weight(name), 0.25)
            self.assertEqual(
                len(line_model.initialize(36, depth=depth)["blocks"]), depth
            )

    def test_timing_order_and_paired_medians(self):
        names = ["transformer", *replay.DEPTH]
        orders = [speed.order(names, i) for i in range(speed.ROUNDS)]
        for col in zip(*orders, strict=True):
            for name in names:
                self.assertEqual(col.count(name), 2)
        rows = {
            "transformer": {"seconds": [3.0, 2.0, 1.0]},
            "base": {"seconds": [1.0, 1.0, 1.0]},
        }
        speed.summary(rows)
        self.assertEqual(rows["base"]["speedup"], 2)
        self.assertEqual(rows["base"]["speedup_range"], [1, 3])

    def test_matched_time_between_regular_steps(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "gen-0048").mkdir()
            (root / "gen-0048" / "replay.zst").touch()
            a = SimpleNamespace(
                root=root,
                output=root / "capacity",
                study="capacity",
                seed=33,
                games=3,
                game_seed=42,
            )
            edges = {i: i - 25 for i in range(25, 50)}
            inputs = (np.zeros((24, 16)), np.zeros((24, 18)))
            games = np.zeros((3, 4), dtype="i")
            tick = 0

            def block(state, *args, **kwargs):
                nonlocal tick
                tick += len(state[3]["blocks"]) + 1
                return (*state[:-1], int(state[-1]) + 1000), np.ones((1, 3))

            with (
                patch.object(replay, "load", return_value=(inputs, edges, [])),
                patch.object(replay.scale_trial, "block", block),
                patch.object(replay.trial, "save"),
                patch.object(
                    replay.dt,
                    "measure",
                    side_effect=lambda *a: (games, {"mean_score": 22}),
                ),
                patch.object(
                    replay,
                    "time",
                    SimpleNamespace(time=lambda: 0, monotonic=lambda: tick),
                ),
            ):
                replay.run(a)
            rows = json.loads((a.output / "screen.json").read_text())["results"]
            self.assertEqual(rows["base-48000"]["params"], 268251)
            for key in ["shallow-64000", "deep-28000"]:
                self.assertNotIn("vs_control", rows[key])
                self.assertEqual(rows[key]["time_control_seconds"], 192)
                self.assertEqual(rows[key]["vs_time"], [0] * 3)
            self.assertEqual(rows["deep-96000"]["vs_control"], [0] * 3)
