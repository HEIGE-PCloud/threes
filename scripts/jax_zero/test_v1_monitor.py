import fcntl
import json
import tempfile
import unittest
from pathlib import Path

from . import v1_monitor as monitor


class MonitorTest(unittest.TestCase):
    def test_manual_benchmark_only_active_while_locked(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            out = root / "scaling/0050"
            out.mkdir(parents=True)
            (out / "search-32.json").write_text('{"simulations":32}')
            (out / "live.json").write_text('{"done":12,"games":256}')
            with (out / "benchmark.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                active = monitor.snapshot(root, [])["benchmark"]
                self.assertEqual(active, {"generation": 50, "done": 12, "games": 256})
            snapshot = monitor.snapshot(root, [])
            self.assertIsNone(snapshot["benchmark"])
            self.assertEqual(snapshot["scaling"], [{"generation": 50, "simulations": 32}])

    def test_immutable_generation_history(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.assertEqual(monitor.snapshot(root, [])["history"], [])
            (root / "progress.json").write_text('{"latest":0}')
            for i in [0, 1]:
                folder = root / f"gen-{i:04}"
                folder.mkdir()
                (folder / "metrics.json").write_text(
                    json.dumps(
                        {"generation": i, "curve": [{"norm": 0.4, "clipped": 0.3}]}
                    )
                )
            (root / "live.json").write_text(
                '{"generation":1,"time":2,"phase":"Training"}'
            )
            (root / "failure.json").write_text('{"time":1,"error":"previous process"}')
            snapshot = monitor.snapshot(root, [])
            self.assertEqual(
                snapshot["history"], [{"generation": 0, "norm": 0.4, "clipped": 0.3}]
            )
            self.assertEqual(snapshot["live"]["phase"], "Training")
            (root / "failure.json").write_text('{"time":3,"error":"interrupted"}')
            self.assertEqual(monitor.snapshot(root, [])["live"]["phase"], "Failed")

    def test_exact_rolling_windows_exclude_heldout_games(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for i in range(1, 7):
                folder = root / f"gen-{i:04}"
                folder.mkdir()
                a = np.zeros((2069, 7), dtype="int64")
                a[-21:, 6] = 1
                a[-21:, 3] = 15
                if i == 2:
                    a[:250, 3] = 15
                np.save(folder / "episodes.npy", a)
            result = monitor.recent(root, 6)
            self.assertEqual(result["10000"], {"count": 10000, "wins": 10})
            self.assertEqual(result["50000"], {"count": 12288, "wins": 250})
