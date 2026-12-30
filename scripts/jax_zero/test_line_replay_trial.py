import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from . import line_replay_trial as replay
from . import scale_trial as scale
from .test_line_model import examples


class ReplayTests(unittest.TestCase):
    def test_weight_grid_uses_full_window(self):
        names, steps = replay.STUDIES["weights"]
        self.assertEqual(
            [replay.score_weight(x) for x in names], [0.25, 0.5, 0.125, 0.0625]
        )
        for name in names:
            for step in steps:
                self.assertEqual(replay.window(name, step), (25, 44))
        rows = {
            f"{name}-96000": {
                "mean_score": 100 + i,
                "score_weight": replay.score_weight(name),
                "vs_control": [i, -1, i + 1],
            }
            for i, name in enumerate(names)
        }
        self.assertIn("0.0625", replay.findings("weights", rows, 96000)[0])

    def test_no_future_training_rows(self):
        for step in (1, 48000, 96000):
            self.assertEqual(replay.window("short", step), (42, 44))
            self.assertEqual(replay.window("wide", step), (25, 44))
            for a, b in (("short", "smallq"), ("wide", "wideq")):
                self.assertEqual(replay.window(a, step), replay.window(b, step))
                self.assertEqual(replay.score_weight(a), 1.0)
                self.assertEqual(replay.score_weight(b), 0.25)
        for cycle in range(4):
            for step in (cycle * 48000 + 1, (cycle + 1) * 48000):
                for name in ("rolling", "faster", "rolling8"):
                    self.assertEqual(
                        replay.window(name, step), (26 + cycle, 45 + cycle)
                    )
                self.assertEqual(replay.window("frozen", step), (25, 44))
                self.assertEqual(replay.window("fixed4", step), (25, 44))
        with self.assertRaises(ValueError):
            replay.window("rolling", 192001)

    def test_sliced_minibatch_matches_compact_input(self):
        rows = examples()
        rows[:, 26:30] = [1, 0, 0, 0]
        rows[:, 30:] = [12, 17, 30000, 200]
        rows[2, 22:26] = 0
        state = scale.initial(replay.trial.init("lines", 3))
        key = jax.random.key(505)

        def block(x, start, factor):
            return scale.block(
                state,
                x[:, :16].astype("u1"),
                x[:, 16:],
                key,
                batch=4,
                steps=2,
                valid_rows=np.int32(2),
                row_start=np.int32(start),
                lr_scale=np.float32(factor),
                online=True,
            )

        padded, stats = block(rows, 1, 1)
        compact, _ = block(rows[1:], 0, 1)
        for a, b in zip(jax.tree.leaves(padded), jax.tree.leaves(compact), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-6)
        _, higher = block(rows, 1, 4)
        np.testing.assert_allclose(higher[:, 2], stats[:, 2] * 4)

    def test_historical_lane_checkpoints(self):
        report, calls = self.historical("rotation")
        self.assertEqual(len(report["results"]), 13)
        self.assertEqual(report["results"]["faster-192000"]["vs_rolling"], [0, 0, 0])
        self.assertEqual(calls[1], (96000, 0, 1.0))
        self.assertEqual(calls[193], (96000, 1, 1.0))
        self.assertEqual(calls[385], (96000, 1, 4.0))
        self.assertEqual(calls[-1], (287000, 4, 4.0))

    def test_rate_replication(self):
        report, calls = self.historical("rates")
        self.assertEqual(len(report["results"]), 17)
        self.assertEqual(calls[1], (96000, 1, 1.0))
        self.assertEqual(calls[193], (96000, 1, 4.0))
        self.assertEqual(calls[385], (96000, 0, 4.0))
        self.assertEqual(calls[576], (287000, 0, 4.0))
        self.assertEqual(calls[-1], (287000, 4, 8.0))
        for arm in ("fixed4", "rolling8"):
            self.assertEqual(report["results"][f"{arm}-192000"]["vs_faster"], [0, 0, 0])

    def test_rate_source(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "weights"
            source.mkdir()
            (source / "screen.json").write_text(
                '{"settings":{"study":"weights","seed":11414}}'
            )
            (source / "live.json").write_text('{"phase":"Completed"}')
            out = Path(d) / "rates"
            with patch.object(
                replay.trial, "restore", return_value=(96000,)
            ) as restore:
                replay.start_state("rates", 11414, out)
                self.assertEqual(
                    restore.call_args.args[0], source / "wideq-state-96000.npz"
                )
                with self.assertRaises(ValueError):
                    replay.start_state("rates", 11410, out)

    def historical(self, study):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / study
            (Path(d) / "gen-0048").mkdir()
            (Path(d) / "gen-0048" / "replay.zst").touch()
            a = SimpleNamespace(
                output=out,
                study=study,
                root=Path(d),
                seed=1,
                games=3,
                game_seed=301,
            )
            edges = {i: i - 25 for i in range(25, 50)}
            inputs = (np.zeros((24, 16)), np.zeros((24, 18)))
            games = np.zeros((3, 4), dtype="i")
            games[:, 0] = np.arange(301, 304)
            calls = []

            def block(state, *args, **kwargs):
                calls.append(
                    (
                        int(state[-1]),
                        int(kwargs["row_start"]),
                        float(kwargs["lr_scale"]),
                    )
                )
                return (*state[:-1], int(state[-1]) + 1000), np.ones((1, 3))

            def measure(*args):
                return games, {"mean_score": 100}

            with (
                patch.object(replay, "load", return_value=(inputs, edges, [])),
                patch.object(replay, "start_state", return_value=(1, 2, 3, 4, 96000)),
                patch.object(replay.trial, "save"),
                patch.object(replay.dt, "measure", measure),
                patch.object(scale, "block", block),
                patch.object(replay.ev, "save", wraps=replay.ev.save) as save,
            ):
                replay.run(a)
                self.assertTrue(save.called)
            report = json.loads((out / "screen.json").read_text())
            return report, calls
