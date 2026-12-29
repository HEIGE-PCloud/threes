import unittest

from . import network, rollout, search_trial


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
