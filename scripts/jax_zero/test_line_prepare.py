import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import attention, budget_search, game, learn, line_model, search
from . import line_prepare as p
from . import line_students as students


class PreparationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def args(self, study, seed=100):
        return SimpleNamespace(
            root=self.root,
            output=self.root / study,
            seed=11414,
            study=study,
            games=4,
            game_seed=seed,
        )

    def read(self, a):
        live = json.loads((a.output / "live.json").read_text())
        self.assertEqual(live["phase"], "Completed")
        self.assertEqual(live["done"], live["total"])
        return json.loads((a.output / "screen.json").read_text())

    def fake(self, model, n, count, report, seed, tree="baseline"):
        report(n, 80, count, count)
        return np.array([[seed + i, 80, 500 + n + i, 9] for i in range(count)])

    def test_early_tile_ranks_and_nonnegative_utility(self):
        board = jnp.arange(9, 16)[:, None]
        utility = search.outcome_model({}, utility=p.TILES["early"][1]).utility
        value = search.outcome_value(board, utility)
        np.testing.assert_allclose(
            value, np.array([0, 1, 3, 7, 15, 31, 63]) / 63, rtol=1e-6
        )
        np.testing.assert_allclose(
            search.outcome_value(board, utility, jnp.zeros((7, 6))), value
        )
        for bad in [(), (0, 0), (1, -1), (1, np.nan), (1,) * 8]:
            with self.assertRaises(ValueError):
                search.outcome_model({}, utility=bad)
        keys = jax.random.split(jax.random.key(5), 4)
        states = jax.vmap(game.opening)(keys)
        w = line_model.initialize(4)
        run = jax.jit(lambda model: search.evaluate(model, states)[1].value)
        for rank in range(9, 16):
            bias = jnp.full(58, -40.0).at[rank - 9].set(40.0)
            weights = {**w, "value": (jnp.zeros_like(w["value"][0]), bias)}
            v = run(search.outcome_model(weights, utility=p.TILES["early"][1]))
            np.testing.assert_allclose(
                v, 0 if rank == 9 else 2 ** (rank - 10) / 63, atol=1e-6
            )

    def test_weights_and_confirmation(self):
        a = self.args("tile-weights")

        def play(net, *args, **kwargs):
            games = self.fake(net, *args, **kwargs)
            games[:, 2] += round(1000 * float(net.utility[-1]))
            return games

        with (
            patch.object(p.outcomes, "source"),
            patch.object(p, "checkpoint", return_value={}),
            patch.object(p.ev, "play", play),
        ):
            p.run(a)
            self.assertEqual(len(self.read(a)["results"]), 5)
            b = self.args("tile-confirm", 150)
            p.run(b)
            self.assertEqual(self.read(b)["settings"]["arms"], ["base", "score"])
            with self.assertRaisesRegex(ValueError, "overlapping"):
                p.tile_arms(self.args("tile-confirm", 101))

    def test_crossed_reuses_paired_deals(self):
        a = self.args("tile-control")
        for n, folder in (
            (32, "outcome-screen"),
            (256, "outcome-full"),
            (0, "outcomes"),
        ):
            path = self.root / folder
            path.mkdir()
            orig = self.fake(None, n, 4, lambda *_: None, seed=200 + n)
            info = {
                "settings": {
                    "study": folder,
                    "seed": a.seed,
                    "steps": p.outcomes.STEPS,
                    "batch": 2048,
                    "games": 4,
                    "game_seed": 200 + n,
                    "simulations": n,
                    "milestone_weights": [1, 2, 4, 8],
                    "explore": False,
                },
                "results": {},
            }
            for key, delta in (("score", -10), ("milestone", 25)):
                games = orig.copy()
                games[:, 2] += delta
                info["results"][key] = p.ev.summary(games)
                np.save(path / f"{key}.npy", games)
            p.ev.save(path / "screen.json", info)
            p.ev.save(path / "live.json", {"phase": "Completed"})
        with (
            patch.object(p, "checkpoint", return_value={}),
            patch.object(p.ev, "play", self.fake),
        ):
            p.run(a)
        rows = self.read(a)["results"]
        self.assertEqual(rows["swap-256"]["vs_control"], [10] * 3)
        self.assertEqual(rows["multi-32"]["vs_swap"], [25] * 3)

    def test_adaptive_visits(self):
        keys = jax.random.split(jax.random.key(72), 8)
        states = jax.vmap(game.opening)(keys)
        net = search.outcome_model(
            attention.mixed(line_model.initialize(7)), milestones=True
        )
        targets = {
            k: fn(net, states, keys)[0].policy
            for k, fn in students.kernels(False).items()
        }
        actual, _ = jax.jit(
            lambda w, s, k: budget_search.capped(w, s, k, explore=True)
        )(net, states, keys)
        np.testing.assert_allclose(targets["adaptive"], actual.policy, atol=1e-6)
        for v in targets.values():
            np.testing.assert_allclose(v.sum(1), 1.0)
        rows = jnp.concatenate(
            [actual.observation, actual.policy, jnp.full((8, 4), jnp.nan)], 1
        )
        self.assertTrue(np.isfinite(learn.outcome_loss(net.weights, rows, "policy")))

    def test_budget_play(self):
        a = self.args("play-budget")

        def timed(fn, args, count):
            sims, tree = fn
            mask = np.ones(4, bool)
            if tree == "adaptive":
                mask[1:] = False
            visits = np.where(mask, sims, 64)[:, None]
            return float(visits.mean()), (SimpleNamespace(visits=visits), mask)

        seen = []

        def play(*args, **kwargs):
            seen.append((args[1], kwargs["tree"]))
            return self.fake(*args, **kwargs)

        with (
            patch.object(p.outcomes, "source"),
            patch.object(p, "checkpoint", return_value={}),
            patch.object(p.ev, "play", play),
            patch.object(p.efficiency, "panel", return_value=(None, None, None)),
            patch.object(p.efficiency, "policy", lambda tree, n, explore: (n, tree)),
            patch.object(p.efficiency, "elapsed", timed),
            patch.object(jax, "jit", lambda f: f),
        ):
            p.run(a)
        self.assertEqual(
            seen,
            [(256, "baseline"), (128, "baseline"), (64, "baseline"), (256, "adaptive")],
        )
        self.assertAlmostEqual(
            self.read(a)["results"]["adaptive"]["speedup"], 256 / 112
        )

    def test_four_round_grid(self):
        a = self.args("update-grid")
        calls = []
        strata = []

        def block(state, boards, other, key, **kwargs):
            if kwargs["row_start"].ndim:
                strata.append(
                    (int(state[-1]), kwargs["row_start"], kwargs["valid_rows"])
                )
                return (*state[:4], state[-1] + 1000), np.ones((1, 3))
            calls.append(
                (
                    int(state[-1]),
                    int(kwargs["row_start"]),
                    float(kwargs["lr_scale"]),
                    kwargs["outcome"],
                )
            )
            return (*state[:4], state[-1] + 1000), np.ones((1, 3))

        data = (
            (np.zeros((24, 16)), np.zeros((24, 18))),
            {i: i - 25 for i in range(25, 50)},
            np.zeros((1024, 34)),
        )
        with (
            patch.object(p.outcomes, "source"),
            patch.object(p, "restore", return_value=(0, 0, 0, {}, 96000)),
            patch.object(p.ev, "play", self.fake),
            patch.object(students.replay, "load", return_value=data),
            patch.object(p.attention, "mixed", lambda x: x),
            patch.object(p.trial, "save"),
            patch.object(p.outcomes, "held_out", return_value=(0.5, 1.0)),
            patch.object(p.scale_trial, "block", block),
        ):
            p.run(a)
            recent = self.args("recency")
            p.run(recent)
        rows = self.read(a)["results"]
        self.assertEqual(len(rows), 31)
        self.assertEqual(len(calls), 673)
        self.assertEqual({x[1] for x in calls}, {1, 2, 3, 4})
        self.assertEqual(sum(x[0] == 96000 for x in calls), 7)
        self.assertEqual({x[2] for x in calls}, {4.0, 8.0})
        self.assertEqual({x[3] for x in calls}, {"multi"})
        report = self.read(recent)["results"]
        self.assertEqual(len(report), 11)
        self.assertEqual(report["recent-4"]["vs_control"], [0, 0, 0])
        self.assertEqual(len(strata), 193)
        for index, (age, low, width) in enumerate(strata[1:]):
            r = (index % 96) // 24 + 1
            self.assertEqual(age, 96000 + (index % 96) * 1000)
            if index < 96:
                np.testing.assert_array_equal(low, r)
                np.testing.assert_array_equal(width, 20)
            else:
                np.testing.assert_array_equal(low, np.repeat([r, r + 15], 1024))
                np.testing.assert_array_equal(width, np.repeat([15, 5], 1024))

    def test_recency_bounds_support_per_draw_jax_sampling(self):
        low, width = students.sample_bounds(15, 300, 258)
        draws = jax.random.randint(jax.random.key(33), (2048,), 0, width) + low
        self.assertTrue(np.all((draws[:1024] >= 15) & (draws[:1024] < 258)))
        self.assertTrue(np.all((draws[1024:] >= 258) & (draws[1024:] < 315)))
        with self.assertRaises(ValueError):
            students.sample_bounds(15, 300, 315)

    def test_four_students_share_untouched_start(self):
        a = self.args("visit-budget")
        calls = []

        def fake_labels(s, teacher, held):
            keys = ["held"] if held else list(p.BUDGETS)
            return np.ones((1024, 34), "f"), {k: np.full((1024, 4), 0.25) for k in keys}

        def train(
            s, state, boards, other, key, start, count, updates, mult, mode, *args
        ):
            calls.append((int(state[-1]), mode))
            np.testing.assert_array_equal(np.asarray(other)[:, 14:], 0)
            return state, 1.0

        with (
            patch.object(p.outcomes, "source"),
            patch.object(p, "restore", return_value=(0, 0, 0, {}, 96000)),
            patch.object(p.ev, "play", self.fake),
            patch.object(students, "relabel", fake_labels),
            patch.object(p.attention, "mixed", lambda x: x),
            patch.object(p.trial, "save"),
            patch.object(students, "fit", train),
            patch.object(students, "priors", return_value=np.full((1024, 4), 0.25)),
        ):
            p.run(a)
        self.assertEqual(len(self.read(a)["results"]), 5)
        self.assertEqual(calls, [(96000, "policy")] * 4)
