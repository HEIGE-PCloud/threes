import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from . import line_actor, line_model, training_search, v1, v1_stream


class LineActorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.report = self.root / "screen.json"
        coef = tuple(float(i) for i in range(len(training_search.FEATURES)))
        self.plan = training_search.Plan("learned", coef, coef)
        self.screen = {
            "settings": {
                "study": "deep-routing",
                "model": "wideq-96000",
                "milestones": [1, 2, 4, 8],
                "features": list(training_search.FEATURES),
                "explore": True,
                "batch": v1.BATCH,
                "plans": {"net": self.plan.settings(v1.BATCH, v1.SIMULATIONS)},
            },
            "results": {"net": {"relative_time": 3.5}},
            "short_answer": "Completed",
        }
        v1.save(self.report, self.screen)

    def test_pin(self):
        def choose():
            return line_actor.prepare(self.root, report=self.report, variant="net")

        self.assertEqual(choose(), self.plan)
        self.assertEqual(choose(), line_actor.prepare(self.root))
        with self.assertRaises(ValueError):
            line_actor.prepare(self.root, variant="base")
        del self.screen["short_answer"]
        v1.save(self.report, self.screen)
        with self.assertRaises(ValueError):
            choose()
        self.assertEqual(line_actor.prepare(self.root), self.plan)
        with patch.object(v1, "BATCH", 2048), self.assertRaises(ValueError):
            line_actor.prepare(self.root)
        with self.assertRaises(ValueError):
            line_actor.model({})

    def test_no_predictor_or_report_needed_for_native_rules(self):
        for mode in ("policy", "drift"):
            root = self.root / mode
            root.mkdir()
            pinned = line_actor.prepare(root, variant=mode + "768")
            self.assertEqual(pinned, training_search.Plan(mode, direct=3))
            self.assertEqual(line_actor.prepare(root), pinned)

    def test_actor_restarts_exactly(self):
        plan = line_actor.prepare(self.root, report=self.report, variant="net")
        w = line_actor.model(line_model.initialize(157))
        games = v1_stream.Games(482, 8)
        games.advance(w, 0, simulations=4, chunk=2, tree=plan)
        buf = io.BytesIO()
        games.write(buf)
        buf.seek(0)
        resumed = v1_stream.Games.read(buf)
        games.advance(w, 1, simulations=4, chunk=2, tree=plan)
        resumed.advance(
            w, 1, simulations=4, chunk=2, tree=line_actor.prepare(self.root)
        )
        for a, b in zip(
            jax.tree.leaves(games.stream), jax.tree.leaves(resumed.stream), strict=True
        ):
            np.testing.assert_array_equal(a, b)
        for (_, a, _), (_, b, _) in zip(
            games.history.history, resumed.history.history, strict=True
        ):
            np.testing.assert_array_equal(a.rows, b.rows)
            np.testing.assert_allclose(a.rows[:, :, 26:30].sum(-1), 1)

    def test_collection_uses_current_weights_and_pinned_plan(self):
        line_actor.prepare(self.root, report=self.report, variant="net")
        weights = line_model.initialize(111)
        games = v1_stream.Games(482, 8)
        with patch.object(v1, "collect") as collector:
            with self.assertRaises(ValueError):
                line_actor.collect(self.root, 7, games, weights, self.root)
            games.stream = games.stream._replace(ids=np.arange(v1.BATCH))
            line_actor.collect(self.root, 7, games, weights, self.root)
            collector.assert_called_once()
            self.assertEqual(collector.call_args.kwargs["tree"], self.plan)
            model = collector.call_args.args[3]
            np.testing.assert_array_equal(model.weights["lines"], weights["lines"])
            np.testing.assert_allclose(model.utility, np.array([1, 2, 4, 8]) / 15)
