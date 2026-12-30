import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import line_search_trial as probe


class SearchProbeTest(unittest.TestCase):
    def test_same_seed_reference_and_search_effect(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i, (folder, method, _, _) in enumerate(probe.PAIRS):
                (root / folder).mkdir()
                settings = {
                    "seed": i,
                    "game_seed": 10,
                    "games": 3,
                    "scratch_lines": True,
                    "methods": ["visits", method],
                }
                (root / folder / "screen.json").write_text(
                    json.dumps({"settings": settings})
                )
            a = SimpleNamespace(
                study="policy-search", games=3, game_seed=21, output=root / "output"
            )

            def play(path, sims, games, report, seed):
                self.assertEqual(seed, 21)
                score = (150 if path.parent.name == "score-weight" else 100) + sims
                if "visits" not in path.name:
                    score += 20
                report(sims, 32, games, games)
                return np.array([[seed + i, 12, score + i, 5] for i in range(games)])

            with (
                patch.object(probe.trial, "load", side_effect=lambda p, k: p),
                patch.object(probe.attention, "mixed", side_effect=lambda p: p),
                patch.object(probe.ev, "play", play),
            ):
                probe.run(a)
            rows = json.loads((a.output / "screen.json").read_text())["results"]
            self.assertEqual(len(rows), 8)
            self.assertEqual(rows["quarter1-32"]["vs_control"], [20] * 3)
            self.assertEqual(rows["correct0-32"]["vs_greedy"], [32] * 3)
            self.assertEqual(
                json.loads((a.output / "live.json").read_text())["done"], 24
            )
