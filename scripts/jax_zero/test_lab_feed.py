import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import lab_feed


class LabFeedTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_activity_matches_lab_working_directory_and_job(self):
        commands = [
            ("efficiency", "dataset", "results/search.json", "--mode", "search"),
            ("distill_trial", "fit", "dataset", "results/run"),
            ("distill_trial", "confirm", "results/run", "--models", "model"),
            ("other", "dataset", "results/unrelated"),
            ("efficiency", "dataset", "results/other-run"),
        ]
        files = []
        for i, (name, *args) in enumerate(commands):
            proc = self.root / str(i)
            proc.mkdir()
            (proc / "cwd").symlink_to(proc if i == 4 else self.root)
            file = proc / "cmdline"
            argv = ["python", "-m", f"scripts.jax_zero.{name}", *args, ""]
            file.write_bytes("\0".join(argv).encode())
            files.append(file)
        with (
            patch.object(Path, "cwd", return_value=self.root),
            patch.object(Path, "glob", return_value=files),
        ):
            self.assertEqual(
                lab_feed.activity(),
                {"results/search.json", "fit:results/run", "confirm:results/run"},
            )

    def test_states_and_partial_results(self):
        index = self.root / "index.json"
        self.assertEqual(lab_feed.snapshot(self.root, set(), 1)["jobs"], [])
        jobs = [
            {"file": "screen.json", "live": "live.json", "process": "fit:run"},
            {"file": "confirm.json", "after": "screen.json"},
            {"file": "search.json"},
            {"file": "extra.json", "waiting": "manual"},
        ]
        index.write_text(json.dumps({"jobs": jobs}))
        (self.root / "unlisted.json").write_text('{"private":true}')

        def states(*running):
            snapshot = lab_feed.snapshot(self.root, set(running), 42)
            self.assertEqual(snapshot["now"], 42)
            self.assertEqual(
                [x["file"] for x in snapshot["jobs"]], [x["file"] for x in jobs]
            )
            return [x["state"] for x in snapshot["jobs"]]

        self.assertEqual(states(), ["pending", "queued", "pending", "manual"])
        live = self.root / "live.json"
        live.write_text('{"phase":"Training","done":10}')
        (self.root / "screen.json").write_text('{"results":{"visits":1}}')
        self.assertEqual(
            states("fit:run", str(self.root / "search.json")),
            ["running", "pending", "running", "manual"],
        )
        partial = lab_feed.snapshot(self.root, set(), 43)["jobs"][0]
        self.assertEqual(partial["state"], "interrupted")
        self.assertEqual(partial["progress"]["done"], 10)
        self.assertEqual(partial["report"]["results"]["visits"], 1)
        live.write_text('{"phase":"Completed"}')
        (self.root / "search.json").write_text('{"results":[]}')
        self.assertEqual(states(), ["complete", "pending", "complete", "manual"])

    def test_single_step_count_does_not_interrupt_dashboard(self):
        job = {
            "id": "34",
            "kind": "arch",
            "file": "screen.json",
            "live": "live.json",
            "process": "arch:run",
        }
        (self.root / "index.json").write_text(json.dumps({"jobs": [job]}))
        (self.root / "screen.json").write_text(
            '{"settings":{"steps":96000},"results":{}}'
        )
        (self.root / "live.json").write_text('{"phase":"Playing"}')
        data = lab_feed.snapshot(self.root, {"arch:run"}, 1)
        self.assertEqual(data["jobs"][0]["state"], "running")
        self.assertEqual(data["findings"], [])
        (self.root / "live.json").write_text('{"phase":"Completed"}')
        self.assertEqual(
            lab_feed.snapshot(self.root, set(), 2)["jobs"][0]["state"], "complete"
        )

    def test_outcome_decision_keeps_win_test(self):
        job = {
            "id": "24",
            "kind": "arch",
            "study": "outcome-full",
            "file": "screen.json",
        }
        (self.root / "index.json").write_text(json.dumps({"jobs": [job]}))
        result = {
            "results": {
                "score": {"mean_score": 100},
                "milestone": {"mean_score": 125, "vs_control": [25, 20, 30]},
            },
            "conclusion": "Win test",
        }
        path = self.root / "screen.json"
        path.write_text(json.dumps(result))
        data = lab_feed.snapshot(self.root, set(), 0)
        self.assertIn("125 versus 100", data["jobs"][0]["conclusion"])
        self.assertEqual(data["jobs"][0]["note"], "Win test")
        self.assertIn("25%", data["findings"][0]["text"])
        self.assertEqual(json.loads(path.read_text()), result)

    def test_supplement_is_merged_without_touching_trainer(self):
        job = {
            "id": "06",
            "kind": "arch",
            "file": "screen.json",
            "timing": "timing.json",
            "conclusion": "evaluated",
        }
        (self.root / "index.json").write_text(json.dumps({"jobs": [job]}))
        trainer = self.root / "screen.json"
        initial = {"results": {"lines-24000": {"mean_score": 200}}}
        trainer.write_text(json.dumps(initial))
        pair = {"vs_time": [40, 30, 50]}
        (self.root / "timing.json").write_text(json.dumps({"lines-24000": pair}))
        result = lab_feed.snapshot(self.root, set(), 1)["jobs"][0]
        self.assertEqual(
            result["report"]["results"]["lines-24000"]["vs_time"], pair["vs_time"]
        )
        self.assertEqual(json.loads(trainer.read_text()), initial)
