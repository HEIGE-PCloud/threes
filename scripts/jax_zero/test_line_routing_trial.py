import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import line_routing_trial as study
from . import training_search as ts


class RoutingTrialTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = SimpleNamespace(
            output=self.root / "test",
            seed=11440,
            game_seed=500,
            games=4,
            study="routing-student",
        )
        self.arms = {
            "fixed": ("Fixed 512", 512, "baseline"),
            "adaptive": (
                "Learned",
                256,
                ts.Plan("learned", tuple(range(len(ts.FEATURES))), direct=3),
            ),
            "drift": ("Drift", 256, ts.Plan("drift", direct=3)),
            "policy": ("Policy", 256, ts.Plan("policy", direct=3)),
            "base": ("Fixed 256", 256, "baseline"),
        }
        self.initial = (0, 0, 0, {}, 96000)

    def games(self, score):
        return np.array([[500 + i, 100, score + i, 10] for i in range(4)])

    def results(self):
        self.assertEqual(
            json.loads((self.a.output / "live.json").read_text())["phase"], "Completed"
        )
        return json.loads((self.a.output / "screen.json").read_text())["results"]

    def test_gameplay_uses_distinct_search_and_never_updates(self):
        self.a.study = "routing-play"

        def play(w, n, count, report, seed, tree):
            self.assertEqual(seed, 500)
            return self.games(
                n
                if tree == "baseline"
                else {"learned": 620, "drift": 601, "policy": 512}[tree.mode]
            )

        with (
            patch.object(study, "inputs", return_value=(self.initial, {}, self.arms)),
            patch.object(study.prep.ev, "play", play),
            patch.object(study.students, "fit") as fit,
        ):
            study.run(self.a)
            fit.assert_not_called()
        rows = self.results()
        self.assertEqual(rows["drift"]["vs_learned"][0], -19)
        self.assertEqual(rows["drift"]["vs_control"][0], 89)
        self.assertEqual(rows["drift"]["simulations"], 384)

    def test_matching_checkpoints_and_data(self):
        ages = []

        def labels(s, teacher, held, **kwargs):
            if held:
                self.assertEqual(kwargs, {"first": 41, "reference": 2048})
                names = ["held"]
            else:
                self.assertEqual(kwargs["arms"], self.arms)
                names = list(self.arms)
                s.settings["label_seconds_per_panel"] = {k: 0.1 for k in names}
            return np.ones((1024, 34), "f"), {
                k: np.full((1024, 4), 0.25) for k in names
            }

        def fit(
            s,
            state,
            boards,
            other,
            key,
            start,
            count,
            steps,
            mult,
            mode,
            offset,
            total,
            name,
        ):
            self.assertEqual(mode, "policy")
            np.testing.assert_array_equal(np.asarray(other)[:, 14:], 0)
            ages.append(int(state[-1]))
            return (*state[:4], state[-1] + steps), 1.0

        with (
            patch.object(study, "inputs", return_value=(self.initial, {}, self.arms)),
            patch.object(study.students, "relabel", labels),
            patch.object(study.students, "fit", fit),
            patch.object(
                study.students, "priors", return_value=np.full((1024, 4), 0.25)
            ),
            patch.object(
                study.students,
                "greedy",
                side_effect=[self.games(i * 10 + 100) for i in range(11)],
            ),
            patch.object(study.attention, "mixed", lambda x: x),
            patch.object(study.trial, "save"),
        ):
            study.run(self.a)
        rows = self.results()
        self.assertEqual(ages, [96000, 97000] * 5)
        self.assertEqual(rows["drift-4000"]["vs_learned"][0], 20)
        self.assertEqual(rows["adaptive-1000"]["vs_control"][0], 20)
        self.assertEqual(rows["policy-4000"]["train_seconds"], 2.0)
