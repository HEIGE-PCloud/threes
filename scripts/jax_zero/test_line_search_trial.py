import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import line_search_trial as probe


class SearchProbeTest(unittest.TestCase):
    def test_depth_search_matches_architectures_and_control(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "capacity"
            path.mkdir()
            a = SimpleNamespace(
                study="depth-search", games=4, game_seed=900, output=root / "details"
            )
            meta = {
                "study": "capacity",
                "arms": list(probe.replay.DEPTH),
                "seed": 123,
                "games": 4,
                "game_seed": 800,
            }
            models = {
                "base-96000": 3,
                "deep-96000": 6,
                "deep-48000": 6,
                "shallow-96000": 2,
            }
            rows = {
                k: {"depth": depth, "step": int(k.split("-")[1]), "score_weight": 0.25}
                for k, depth in models.items()
            }
            probe.ev.save(path / "screen.json", {"settings": meta, "results": rows})
            probe.ev.save(path / "live.json", {"phase": "Completed"})

            def restore(file, template):
                self.assertEqual(models[file.stem], len(template["blocks"]))
                return list(models).index(file.stem)

            def play(index, sims, games, report, seed):
                self.assertEqual(seed, a.game_seed)
                report(sims, 100, games, games)
                return np.array(
                    [[seed + i, 100, 200 + 10 * index + sims, 11] for i in range(games)]
                )

            with (
                patch.object(probe.trial, "restore", restore),
                patch.object(probe.attention, "mixed", lambda w: w),
                patch.object(probe.ev, "play", play),
            ):
                probe.run(a)
            result = json.loads((a.output / "screen.json").read_text())
            self.assertEqual(len(result["results"]), 8)
            for i, arm in enumerate(("base", "deep", "halfdeep", "shallow")):
                found = result["results"][f"{arm}0-256"]
                self.assertEqual(found["vs_control"], [10 * i] * 3)
                self.assertEqual(found["vs_greedy"], [256] * 3)
            rows["deep-48000"]["depth"] = 3
            with self.assertRaisesRegex(ValueError, "capacity checkpoint"):
                probe.checkpoint(path, "halfdeep", {"results": rows})

    def test_choose_new_deals_by_search_mean(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weight-search"
            path.mkdir()
            a = SimpleNamespace(
                study="full-search", games=3, game_seed=101, output=Path(d) / "next"
            )
            (path / "live.json").write_text('{"phase":"Completed"}')
            (path / "screen.json").write_text(
                json.dumps(
                    {
                        "settings": {
                            "study": "weight-search",
                            "games": 3,
                            "game_seed": 98,
                        },
                        "results": {
                            "wideq0-32": {"mean_score": 400},
                            "half0-32": {"mean_score": 100},
                            "eighth0-32": {"mean_score": 200},
                            "sixteenth0-32": {"mean_score": 150},
                            "sixteenth0-0": {"mean_score": 500},
                        },
                    }
                )
            )
            budget, groups = probe.plan(a)
            self.assertEqual(budget, 256)
            self.assertEqual([arm for _, arm in groups[0][1]], ["wideq", "eighth"])
            a.game_seed = 100
            with self.assertRaisesRegex(ValueError, "overlapping"):
                probe.plan(a)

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
