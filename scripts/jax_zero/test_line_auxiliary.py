import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import learn, line_model, network, scale_trial
from . import line_auxiliary as study
from .test_line_model import examples


def batch():
    rows = examples()[[0, 1, 0, 1]]
    rows[:, 26] = 1.0
    rows[:, 30] = [8, 11, 14, 15]
    rows[:, 31] = [50, 51, 1, 1]
    rows[:, 32:] = [90000, 12000]
    return rows


class AuxiliaryTest(unittest.TestCase):
    def test_replication_pairs_by_depth_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = SimpleNamespace(
                root=root,
                output=root / "aux-replication",
                seed=11416,
                game_seed=754000000,
                games=4,
                study="aux-replication",
            )

            def panel(depth, sims):
                return np.array(
                    [
                        [a.game_seed + i, 100, 1000 * depth + sims + i, 11]
                        for i in range(a.games)
                    ]
                )

            controls = {
                (depth, sims): (panel(depth, sims), float(depth))
                for depth in (3, 6)
                for sims in (0, 256)
            }

            def train(s, bounds, arms):
                self.assertEqual(
                    [(n, d) for _, n, d in arms.values()], [(0, 3), (0, 6)]
                )
                return {"none3": (3, 3.0), "none6": (6, 6.0)}, None

            def play(model, sims, count, report, seed, tree):
                self.assertEqual((seed, count), (a.game_seed, a.games))
                return panel(model, sims) + np.array([0, 0, 10 * model, 0])

            with (
                patch.object(study, "depth_controls", return_value=({}, controls)),
                patch.object(study, "train", train),
                patch.object(study.ev, "play", play),
            ):
                study.replicate(a)
            r = json.loads((a.output / "screen.json").read_text())["results"]
            self.assertEqual(len(r), 8)
            for depth, sims in controls:
                self.assertEqual(
                    r[f"none{depth}-{sims}"]["vs_control"], [10 * depth] * 3
                )
            live = json.loads((a.output / "live.json").read_text())
            self.assertEqual((live["done"], live["total"]), (16, 16))

    def test_unchanged_kept_gradients(self):
        rows = jnp.asarray(batch())
        w = line_model.initialize(17)
        _, y = network.forward(w, rows)
        aux = learn.loss_terms(w, rows)[3]
        expected = (
            jax.nn.softplus(y[:, :8]) - learn.outcome_targets(rows) * y[:, :8]
        ).mean(1)
        np.testing.assert_allclose(aux, expected, rtol=1e-6)
        np.testing.assert_array_equal(learn.outcome_targets(rows)[:, 7], [0, 1, 0, 1])

        def grad(count):
            return jax.grad(
                lambda net: scale_trial.weighted_loss(net, rows, 0.25, aux_count=count)
            )(w)

        original = grad(8)
        for count in (0, 7):
            new = grad(count)
            for a, b in zip(original["value"], new["value"], strict=True):
                np.testing.assert_array_equal(b[..., count:8], 0.0)
                np.testing.assert_allclose(a[..., :count], b[..., :count], atol=1e-7)
                np.testing.assert_allclose(a[..., 8:], b[..., 8:], atol=1e-7)
            np.testing.assert_allclose(original["policy"][0], new["policy"][0])
        with self.assertRaises(ValueError):
            learn.loss_terms(w, rows, aux_count=5)

    def test_same_deals_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = SimpleNamespace(
                root=root,
                output=root / "auxiliary",
                seed=11414,
                game_seed=753000000,
                games=4,
                study="auxiliary",
            )
            games = np.array([[a.game_seed + i, 100, 200 + i, 10] for i in range(4)])
            for name in ("weights", "outcome-full"):
                p = root / name
                p.mkdir()
                settings = {
                    "study": name,
                    "seed": a.seed,
                    "game_seed": a.game_seed if name == "outcome-full" else 60,
                    "games": 4,
                    "batch": 2048,
                    "steps": [24000, 48000, 96000],
                    "age": 0,
                    "boundaries": {"25": 0, "45": 4},
                    "simulations": 256,
                    "score_discount": 0.995,
                    "explore": False,
                }
                results = {
                    "score": study.ev.summary(games),
                    "wideq-96000": {
                        "first": 25,
                        "last": 44,
                        "score_weight": 0.25,
                        "train_seconds": 1.0,
                    },
                }
                study.ev.save(
                    p / "screen.json", {"settings": settings, "results": results}
                )
                study.ev.save(p / "live.json", {"phase": "Completed"})
            np.save(root / "outcome-full/score.npy", games)
            study.trial.save(
                root / "weights/wideq-96000.npz", line_model.initialize(a.seed)
            )
            a.game_seed += 1
            with self.assertRaisesRegex(ValueError, "mismatched reference"):
                study.reference(a)
            a.game_seed -= 1
            rows = batch()
            data = (
                (rows[:, :16].astype("uint8"), rows[:, 16:]),
                {25: 0, 45: 4},
                np.tile(rows, (256, 1)),
            )
            calls = []

            def play(net, sims, count, report, seed, tree):
                self.assertEqual((seed, count), (a.game_seed, 4))
                calls.append(sims)
                report(sims, 16, 4, 4)
                return games + np.array([0, 0, len(calls), 0])

            def step(state, *args, **kwargs):
                next_state, stats = block(state, *args, **kwargs, batch=4, steps=1)
                return (*next_state[:-1], jnp.int32(96000)), stats

            block = scale_trial.block
            with (
                patch.object(study.replay, "load", return_value=data),
                patch.object(study.ev, "play", play),
                patch.object(scale_trial, "block", step),
                patch.object(scale_trial, "INTERVAL", 96000),
            ):
                study.run(a)
            report = json.loads((a.output / "screen.json").read_text())
            self.assertEqual(calls, [0, 0, 0, 256, 256])
            self.assertEqual(report["results"]["tiles-256"]["vs_control"], [4] * 3)
            self.assertEqual(report["results"]["none-256"]["vs_tiles"], [1] * 3)
            self.assertEqual(
                json.loads((a.output / "live.json").read_text())["phase"], "Completed"
            )
