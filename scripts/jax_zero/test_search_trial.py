import csv
import json
import tempfile
import unittest
from pathlib import Path

from . import compare_search, network, rollout, search_trial


class SearchTrialTest(unittest.TestCase):
    def test_paired_matches_independent_games(self):
        models = [network.initialize(i) for i in (42, 99)]
        for sims in (0, 4):
            with self.subTest(simulations=sims):
                actual = sorted(
                    search_trial.paired_games(models, 0.995, 117, 6, sims, 8)
                )
                expected = []
                for i, model in enumerate(models):
                    for seed, rows in rollout.episodes(
                        model, 0.995, 117, 6, 6, sims, 8, False
                    ):
                        expected.append(
                            (i, seed, len(rows), int(rows[-1, 32]), int(rows[-1, 30]))
                        )
                self.assertEqual(actual, sorted(expected))

    def test_compare_by_deal(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            cfg = {"generations": [25, 65], "seed": 11, "games": 2, "simulations": [32]}
            (output / "settings.json").write_text(json.dumps(cfg))
            rows = (
                "generation,simulations,seed,moves,score,rank\n"
                "25,32,11,12,30,9\n25,32,12,13,100,9\n"
                "65,32,12,12,120,9\n65,32,11,13,50,9\n"
            )
            path = output / "games-32.csv"
            path.write_text(rows)
            compare_search.summarize(output)
            with (output / "differences.csv").open() as f:
                diff = next(csv.DictReader(f))
            self.assertEqual(
                [float(diff[k]) for k in ("difference", "ci025", "ci975")], [20, 20, 20]
            )
            path.write_text(rows.replace("65,32,12", "65,32,11"))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                compare_search.summarize(output)
