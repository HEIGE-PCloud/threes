import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import (
    attention,
    game,
    lab_analysis,
    learn,
    line_model,
    scale_trial,
    search,
)
from . import line_outcomes as trial
from .test_line_model import examples


class OutcomeTest(unittest.TestCase):
    def test_bonus_changes_selection(self):
        node = search.Evaluation(jnp.array([0.9, 0.1, 0.0, 0.0]), 0.0, 0.0, -1)
        visits = jnp.array([1, 1, 0, 0])
        total = jnp.array([0.01, 0.05, 0.0, 0.0])
        self.assertEqual(search.select(node, visits, total, True, probability=True), 0)
        self.assertEqual(
            search.select(
                node, visits, total, True, probability=True, exploration=search.PUCT / 4
            ),
            1,
        )

    def test_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            a = SimpleNamespace(
                study="outcome-puct",
                output=Path(d) / "probe",
                games=3,
                seed=11414,
                game_seed=102,
            )
            seen = []

            def play(net, sims, count, report, seed):
                self.assertEqual((sims, count, seed), (32, 3, 102))
                bonus = round(float(net.exploration) * 100000)
                milestone = float(net.utility[0]) > 0
                seen.append((milestone, bonus))
                report(sims, 12, count, count)
                return np.array(
                    [
                        [seed + i, 40, bonus + 100 * int(milestone), 11]
                        for i in range(count)
                    ]
                )

            with (
                patch.object(trial, "source", return_value={}),
                patch.object(
                    trial.trial, "load", return_value=line_model.initialize(0)
                ),
                patch.object(trial.ev, "play", play),
            ):
                trial.run(a)
            rows = json.loads((a.output / "screen.json").read_text())["results"]
            self.assertEqual(len(set(seen)), 8)
            self.assertEqual(rows["win-quarter"]["vs_control"], [-10600] * 3)
            self.assertEqual(rows["win-quarter"]["vs_default"], [-10500] * 3)
            self.assertEqual(rows["win-quarter"]["vs_milestone"], [-100] * 3)
            self.assertEqual(
                json.loads((a.output / "live.json").read_text())["done"], 24
            )

    def test_paired_win_counts(self):
        baseline = np.zeros((10, 4), int)
        baseline[:, 0] = np.arange(10)
        baseline[:2, 3] = 15
        x = baseline.copy()
        self.assertEqual(trial.paired_wins(x, baseline)["p"], 1)
        x[1:, 3] = 15
        x[0, 3] = 13
        pair = trial.paired_wins(x, baseline)
        self.assertEqual((pair["only"], pair["control_only"]), (8, 1))
        self.assertEqual(pair["p"], 20 / 512)
        with self.assertRaises(ValueError):
            trial.paired_wins(x[::-1], baseline)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def args(study, seed):
                return SimpleNamespace(
                    root=root,
                    output=root / study,
                    study=study,
                    seed=11414,
                    game_seed=seed,
                    games=4,
                )

            base = root / "weights"
            base.mkdir()
            meta = {
                "study": "weights",
                "seed": 11414,
                "game_seed": 50,
                "games": 4,
                "steps": [1],
                "batch": scale_trial.BATCH,
                "held": 1024,
                "boundaries": {"25": 0, "45": 3},
            }
            row = {
                "first": 25,
                "last": 44,
                "score_weight": 0.25,
                "step": 1,
                "train_seconds": 1,
            }
            trial.ev.save(
                base / "screen.json", {"settings": meta, "results": {"wideq-1": row}}
            )
            trial.ev.save(base / "live.json", {"phase": "Completed"})
            trial.trial.save(base / "wideq-1.npz", line_model.initialize(11414))
            rows = examples()[[0, 1, 0]]
            rows[:, 26] = 1.0
            rows[:, 30] = [12, 13, 15]
            sent = []

            def play(net, budget, count, report, seed):
                sent.append((budget, seed, isinstance(net, search.OutcomeModel)))
                report(budget, 16, count, count)
                return np.asarray([[seed + i, 40, 150, 12] for i in range(count)])

            def block(state, *args, **kwargs):
                return (*state[:-1], jnp.int32(1)), np.ones((1, 3))

            data = (
                (rows[:, :16], rows[:, 16:]),
                {25: 0, 45: 3},
                np.repeat(rows[:1], 1024, 0),
            )
            with (
                patch.object(trial, "STEPS", (1,)),
                patch.object(scale_trial, "INTERVAL", 1),
                patch.object(trial.replay, "load", return_value=data),
                patch.object(scale_trial, "block", block),
                patch.object(trial.ev, "play", play),
            ):
                for study, seed in zip(trial.BUDGET, (100, 200, 300), strict=True):
                    a = args(study, seed)
                    trial.run(a)
                    report = json.loads((a.output / "screen.json").read_text())
                    self.assertEqual(
                        json.loads((a.output / "live.json").read_text())["phase"],
                        "Completed",
                    )
                    self.assertEqual(
                        len(report["results"]), 3 if study == "outcomes" else 4
                    )
                    if study != "outcomes":
                        self.assertEqual(
                            lab_analysis.short_answer(
                                {"study": study, "report": report}
                            ),
                            "No clear difference in mean score.",
                        )
                with self.assertRaisesRegex(ValueError, "overlapping"):
                    trial.source(args("outcome-full", 202), "outcome-screen")
            self.assertEqual(
                sent,
                [(0, 100, False)] * 3
                + [
                    (n, s, t)
                    for n, s in ((32, 200), (256, 300))
                    for t in (False, True, True, True)
                ],
            )

    def test_no_score_gradients(self):
        w = line_model.initialize(71)
        rows = (
            jnp.asarray(examples()[[0, 1, 0, 1]])
            .at[:, 30]
            .set(jnp.arange(12, 16))
            .at[:, 26]
            .set(1.0)
        )
        for mode in ("win", "multi"):
            loss = jax.jit(
                jax.value_and_grad(
                    lambda net, r, mode=mode: learn.outcome_loss(net, r, mode)
                )
            )
            clean, grad = loss(w, rows)
            dirty, _ = loss(w, rows.at[:, 32:].set(jnp.nan))
            self.assertTrue(np.isfinite(clean))
            self.assertEqual(clean, dirty)
            for p in grad["value"]:
                np.testing.assert_array_equal(p[..., 8:], 0)
                if mode == "win":
                    np.testing.assert_array_equal(p[..., :6], 0)
                    np.testing.assert_array_equal(p[..., 7], 0)
                self.assertTrue(np.any(p[..., 6]))
            self.assertTrue(np.any(grad["policy"][0]))
        with self.assertRaises(ValueError):
            learn.outcome_loss(w, rows, "score")

    def test_block(self):
        w = line_model.initialize(11)
        rows = examples()[[0, 1, 0, 1]].copy()
        rows[:, 26] = 1.0
        rows[:, 30] = np.arange(12, 16)
        rows[:, 32:] = np.nan
        for mode in ("win", "multi"):
            state, stats = scale_trial.block(
                scale_trial.initial(w),
                rows[:, :16].astype("uint8"),
                rows[:, 16:],
                jax.random.key(7),
                batch=4,
                steps=2,
                bf16=True,
                outcome=mode,
            )
            self.assertEqual(int(state[-1]), 2)
            self.assertTrue(np.isfinite(stats).all())
            np.testing.assert_array_equal(state[0]["value"][1][8:], w["value"][1][8:])

    def test_terminal_and_random_draws(self):
        keys = jax.random.split(jax.random.key(91), 4)
        states = jax.vmap(game.opening)(keys)
        win = jnp.array([14, 14] + [0] * 14)
        lose = jnp.array([12, 5, 6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, 12, 0])
        states = states._replace(
            board=states.board.at[0].set(win).at[1].set(lose),
            hint=states.hint.at[1].set(3),
        )
        w = attention.mixed(line_model.initialize(44))
        run = jax.jit(lambda m, s, k, g: search.search(m, s, k, 8, g))
        for milestones in (False, True):
            model = search.outcome_model(w, milestones=milestones)
            out = run(model, states, keys, 0.0)
            np.testing.assert_array_equal(out.visits.sum(1), 8)
            self.assertEqual(out.action[0], 2)
            np.testing.assert_allclose(out.total[0, 2], 8)
            np.testing.assert_allclose(
                out.total[1].sum(), 8 / 15 if milestones else 0, rtol=2e-6
            )
            self.assertTrue(jnp.all((out.total >= 0) & (out.total <= out.visits)))
            reverse = run(
                model, jax.tree.map(lambda v: v[::-1], states), keys[::-1], 0.995
            )
            np.testing.assert_array_equal(out.visits, reverse.visits[::-1])
            np.testing.assert_allclose(out.total, reverse.total[::-1], atol=1e-6)
