import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import dashboard


class DashboardTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "run"
        self.root.mkdir()
        (self.root / "settings.json").write_text(
            json.dumps({"rounds": 2, "model": "/private/model.npz"})
        )

    def test_only_validated_generations(self):
        self.assertFalse(dashboard.snapshot(self.root)["history"])
        for i in (1, 2):
            folder = self.root / f"gen-{i:04}"
            folder.mkdir()
            (folder / "metrics.json").write_text(json.dumps({"generation": i}))
        (self.root / "progress.json").write_text('{"latest":1,"best":1}')
        result = dashboard.snapshot(self.root)
        self.assertEqual(result["history"], [{"generation": 1}])
        self.assertNotIn("model", result["settings"])

    def test_open_ended_review_and_monitor_state(self):
        (self.root / "settings.json").write_text('{"forever":true,"rounds":2}')
        (self.root / "progress.json").write_text('{"latest":2}')
        self.assertEqual(dashboard.snapshot(self.root)["phase"], "Waiting for results")
        for state in ("failed", "stopped"):
            (self.root / "monitor.json").write_text(json.dumps({"phase": state}))
            self.assertEqual(dashboard.snapshot(self.root)["phase"], state.capitalize())

    def test_live_phase(self):
        log = self.root.with_suffix(".log")
        log.write_text(
            "generation=2 self-play games=2048\nself games=512/2048 elapsed=23s\n"
        )
        self.assertIn("512/2048", dashboard.phase(self.root, 1, 2))
        log.write_text("generation=2 training steps=12000\n")
        self.assertEqual(dashboard.phase(self.root, 1, 2), "Training")
        log.write_text("generation=2 trained seconds=16 loss=3.2 validating\n")
        self.assertEqual(dashboard.phase(self.root, 1, 2), "Validating")
        self.root.with_suffix(".exit").write_text("1")
        self.assertEqual(dashboard.phase(self.root, 1, 2), "Stopped")
        self.assertEqual(dashboard.phase(self.root, 2, 2), "Complete")

    @patch("subprocess.check_output", side_effect=FileNotFoundError)
    def test_no_gpu(self, _):
        self.assertIsNone(dashboard.gpu_status())
