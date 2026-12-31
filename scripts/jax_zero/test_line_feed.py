import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import line_feed


class StudyFeedTest(unittest.TestCase):
    def test_online_and_offline_are_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "swipe-line-v1/run"
            root.mkdir(parents=True)
            with patch.object(line_feed.monitor, "hardware", return_value={}):
                self.assertNotIn("offline", line_feed.snapshot(root, None))
                study = Path(temp) / "swipe-million/results"
                study.mkdir(parents=True)
                (study / "live.json").write_text(json.dumps({"phase": "Training"}))
                (study / "study.lock").touch()
                before = line_feed.snapshot(root, None)
                self.assertEqual(before["offline"]["report"], {})
                (study / "report.json").write_text(json.dumps({"positions": 123}))
                after = line_feed.snapshot(root, None)
                self.assertEqual(after["offline"]["report"]["positions"], 123)
                self.assertFalse(after["offline"]["active"])
                self.assertEqual(before["generations"], after["generations"])
