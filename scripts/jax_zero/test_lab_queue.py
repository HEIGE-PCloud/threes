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
            [
                j["id"]
                for j in registry
                if int(j["id"]) >= 12 and j["waiting"] != "held"
            ],
            [key for key in plan if int(key) >= 12],
        )
        for job in registry:
            if job.get("waiting") == "held":
                self.assertNotIn(job["id"], plan)
                self.assertNotIn("process", job)
                with self.assertRaises(KeyError):
                    lab_queue.command(job, [])

    def test_latest_questions_first(self):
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
            [["13"], ["18"], ["11"], ["10"]],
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

    def test_brief_does_not_leak_full_results(self):
        jobs = [
            {
                "id": "01",
                "state": "complete",
                "title": "Did it work?",
                "conclusion": "123,456 points",
                "tldr": "Yes. Up 8%.",
                "followup": {
                    "question": "At equal time?",
                    "answer": "Too close to tell.",
                },
            },
            {"id": "02", "state": "running", "tldr": "Ignore"},
        ]
        findings = lab_analysis.overview(jobs)
        self.assertEqual(
            [f["text"] for f in findings], ["Yes. Up 8%.", "Too close to tell."]
        )
        self.assertTrue(all(f["ids"] == ["01"] for f in findings))
        del jobs[0]["tldr"]
        self.assertNotIn("123,456", str(lab_analysis.overview(jobs)))

    def test_brief_for_new_search_result(self):
        rows = {
            "wideq0-256": {"label": "20 gen · ¼", "mean_score": 100000},
            "eighth0-256": {
                "label": "20 gen · ⅛",
                "mean_score": 125000,
                "vs_control": [25000, 100, 50000],
            },
        }
        job = {"study": "full-search", "report": {"results": rows}}
        self.assertEqual(lab_analysis.short_answer(job), "⅛ weight beat ¼ by 25%.")
        rows["eighth0-256"].update(
            mean_score=80000, vs_control=[-20000, -30000, -10000]
        )
        self.assertEqual(lab_analysis.short_answer(job), "¼ weight beat ⅛ by 25%.")
        rows["eighth0-256"]["vs_control"] = [-20000, -50000, 10000]
        self.assertIn("Too close to tell", lab_analysis.short_answer(job))

    def test_completed_registry_answers(self):
        folder = Path(__file__).resolve().parents[2] / "experiments/lab-5090"
        jobs = json.loads((folder / "index.json").read_text())["jobs"]
        for job in jobs:
            path = folder / f"experiment-{job['id']}.json"
            if path.exists():
                job.update(state="complete", report=json.loads(path.read_text()))
        for row in lab_analysis.overview(jobs):
            self.assertTrue(row["title"].endswith("?"), row)
            self.assertLessEqual(len(row["text"]), 85)
            self.assertNotRegex(row["text"], r"[0-9],[0-9]{3}|[0-9]{4}|Awaiting review")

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
        self.assertIn("6k updates", preview["text"])
        self.assertNotIn("12k updates", preview["text"])
