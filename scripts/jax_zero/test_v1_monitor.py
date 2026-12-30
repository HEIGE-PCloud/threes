import json
import tempfile
import unittest
from pathlib import Path

from . import v1_monitor as monitor


class MonitorTest(unittest.TestCase):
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
