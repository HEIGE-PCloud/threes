import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import lab_analysis, lab_queue


class QueueTest(unittest.TestCase):
    def test_queue_order_matches_dashboard(self):
        folder = Path(__file__).resolve().parents[2] / "experiments/lab-5090"
        plan = [item["id"] for item in json.loads((folder / "queue.json").read_text())]
        registry = json.loads((folder / "index.json").read_text())["jobs"]
        ids = [item["id"] for item in registry]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(plan), len(set(plan)))
        self.assertTrue(set(plan) <= set(ids))
        # Older completed entries are sorted by result time. Only compare the
        # new studies, which may run out of numerical order.
        self.assertEqual(
            [key for key in ids if int(key) >= 12],
            [key for key in plan if int(key) >= 12],
        )

    def test_merged_findings_count_each_source_once(self):
        jobs = [
            {
                "id": x,
                "state": "complete",
                "modified": t,
                "title": "Q",
                "conclusion": "A",
            }
            for x, t in [("10", 0), ("11", 1), ("18", 2), ("13", 3)]
        ]
        self.assertEqual(
            [x["ids"] for x in lab_analysis.overview(jobs)],
            [["13"], ["18"], ["10", "11"]],
        )

    def test_queue_runs_sequentially_once_preserving_partial_work(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = root / "queue.json"
            plan.write_text(json.dumps([{"id": x, "args": []} for x in "1234"]))
            jobs = [
                {
                    "id": x,
                    "kind": "arch",
                    "file": f"{x}/screen.json",
                    "live": "live.json",
                }
                for x in "1234"
            ]
            (root / "index.json").write_text(json.dumps({"jobs": jobs}))
            (root / "1").mkdir()
            seen = []

            def run(cmd, **kwargs):
                dest = Path(cmd[-1])
                seen.append(dest.name)
                if dest.name == "3":
                    return SimpleNamespace(returncode=1)
                dest.mkdir()
                (dest / "screen.json").write_text('{"results":{}}')
                (dest / "live.json").write_text('{"phase":"Completed"}')
                return SimpleNamespace(returncode=0)

            with (
                patch.object(lab_queue, "ROOT", root),
                patch.object(lab_queue, "PLAN", plan),
                patch.object(lab_queue, "activity", return_value=set()),
                patch.object(lab_queue.subprocess, "run", run),
            ):
                lab_queue.main()
                lab_queue.main()
            self.assertEqual(seen, ["2", "3", "4"])
            self.assertEqual(
                json.loads((root / "job-3.json").read_text())["phase"], "Failed"
            )

    def test_paired_summary_uses_same_step_and_reports_uncertainty(self):
        report = {
            "settings": {"steps": [1000, 2000]},
            "results": {
                "visits-1000": {"mean_score": 0},
                "correct-1000": {"mean_score": 12, "vs_visits": [12, 10, 14]},
                "visits-2000": {"mean_score": 7},
                "correct-2000": {"mean_score": 9, "vs_visits": [2, -1, 5]},
            },
        }
        result = lab_analysis.summarize("fit", report)
        self.assertIn("inconclusive", result["conclusion"])
        self.assertIn("positive", result["note"])
        self.assertIn("versus 7", result["conclusion"])

    def test_overview_uses_only_finished_pairs(self):
        jobs = [{"id": "04", "state": "complete"}, {"id": "05", "state": "running"}]
        self.assertEqual(lab_analysis.overview(jobs)[0]["ids"], ["04"])
        rows = {
            "visits-12000": {"mean_score": 100},
            "visits-48000": {"mean_score": 200},
            "correct-12000": {"vs_visits": [5, 3, 7]},
            "correct-48000": {"vs_visits": [2, -4, 8]},
        }
        jobs[1].update(state="complete", report={"results": rows})
        msg = lab_analysis.overview(jobs)[1]
        self.assertIn("+5.0% at 12k", msg["text"])
        self.assertIn("+1.0% at 48k updates (inconclusive)", msg["text"])

    def test_architecture_overview_requires_both_seeds(self):
        def arch(n, lower):
            report = {
                "settings": {"models": ["standard", "lines"]},
                "results": {
                    "lines-24000": {"vs_control": [20, lower, 40]},
                    "lines-14000": {"vs_time": [50, 30, 70]},
                },
            }
            return {"id": n, "state": "complete", "report": report}

        msg = lab_analysis.overview([arch("06", 3), arch("07", -1)])[0]
        self.assertEqual(msg["ids"], ["06", "07"])
        self.assertEqual(msg["text"].count("Swipe lines"), 1)
        self.assertIn("none", msg["text"])

    def test_preview_pairs_equal_updates(self):
        row = {"mean_score": 100, "train_seconds": 7, "games": 100}
        job = {
            "id": "06",
            "kind": "arch",
            "state": "running",
            "report": {
                "settings": {"steps": [6000, 12000]},
                "results": {
                    "standard-6000": row,
                    "lines-6000": row,
                    "standard-12000": row,
                },
            },
        }
        preview = lab_analysis.overview([job])[0]
        self.assertTrue(preview["interim"])
        self.assertIn("6,000 updates", preview["text"])
        self.assertNotIn("12,000 updates", preview["text"])
