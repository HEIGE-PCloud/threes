import json
import unittest
from types import SimpleNamespace

import numpy as np

from . import line_adaptive as experiment
from . import training_search as ts


class RoutingTests(unittest.TestCase):
    def test_changed_is_not_always_better(self):
        # A correction, a reversal, no deep consensus, and a stable tie
        # broken by the prior. Forced one-hot policies also take precedence.
        a = np.array([1, 2, 1, 2, 3])
        b = np.array([1, 2, 0, 2, 3])
        base = np.array([0, 2, 0, 2, 0])
        deep = np.array([1, 1, 1, 2, 3])
        np.testing.assert_array_equal(
            experiment.benefit(a, b, base, deep), [1, -1, 0, 0, 1]
        )
        policy = np.eye(4)[deep]
        policy[3] = [0, 0.5, 0.5, 0]
        prior = np.full_like(policy, 0.25)
        panel = (None, None, base, None, None, prior, a, b, policy)
        r = SimpleNamespace(
            policy=policy, visits=policy * np.array([2048, 512, 512, 256, 256])[:, None]
        )
        row = experiment.metrics([experiment.evaluate(r, panel, 256)])
        self.assertEqual(row["repeatable_changes"], 2)
        self.assertEqual(row["consensus"], 4)
        self.assertEqual(row["agreement"], 0.75)
        self.assertEqual(row["recovered"], 2)
        self.assertEqual(row["lost"], 1)
        self.assertEqual(row["net"], 1)
        self.assertEqual(row["policy_tv"], 0)
        self.assertEqual(row["promoted_fraction"], 0.5)
        self.assertEqual(row["deep_fraction"], 0.5)
        with self.assertRaises(ValueError):
            experiment.evaluate(
                SimpleNamespace(visits=r.visits, policy=policy * 2), panel, 256
            )

    def test_calibrate_both_stages(self):
        def panel(seed):
            rng = np.random.default_rng(seed)
            x = rng.normal(size=(512, len(ts.FEATURES)))
            y = rng.normal(size=x.shape)
            x[:, 9] = y[:, 9] = 3
            base = np.zeros(len(x), int)
            mid = (y[:, 1] < 0).astype(int)
            teacher = (x[:, 0] > 0).astype(int)
            policy = np.eye(4)[teacher]
            return x, y, base, mid, teacher, policy, teacher, teacher, policy

        for signed in (False, True):
            first, second = experiment.calibrate([panel(10), panel(11)], signed=signed)
            self.assertGreater(first[0], 0)
            self.assertGreater(second[1], 0)
            plan = ts.Plan("learned", first, second)
            settings = json.loads(json.dumps(plan.settings(8192, 256)))
            self.assertEqual(ts.Plan.from_settings(settings, 8192, 256), plan)
            self.assertEqual(
                hash(plan), hash(ts.Plan.from_settings(settings, 8192, 256))
            )
            with self.assertRaises(ValueError):
                ts.Plan.from_settings(settings, 2048, 256)
            with self.assertRaises(ValueError):
                ts.Plan.from_settings(settings, 8192, 128)
            settings["features"].reverse()
            with self.assertRaises(ValueError):
                ts.Plan.from_settings(settings, 8192, 256)

    def test_bad_calibration(self):
        with self.assertRaises(ValueError):
            experiment.fit(np.ones((10, 2)), np.ones(10))
        with self.assertRaises(ValueError):
            ts.Plan.from_settings({"selector": {}}, 8192, 256)

    def test_time_comparison_reuses_original_rule(self):
        first = tuple(range(len(ts.FEATURES)))
        saved = ts.Plan("learned", first, first[::-1])
        data = {
            "short_answer": "Completed",
            "settings": {
                "seed": 123,
                "study": "deep-routing",
                "model": "wideq-96000",
                "check": [47, 48],
                "calibration": [45, 46],
                "milestones": [1, 2, 4, 8],
                "explore": True,
                "plans": {"learned": saved.settings(8192, 256)},
            },
        }
        arms = experiment.timing_arms(data, 123)
        self.assertEqual(arms["learned"][-1], saved)
        self.assertEqual(arms["direct768"][-1], ts.Plan("learned", first, direct=3))
        with self.assertRaises(ValueError):
            experiment.timing_arms(data, 124)
