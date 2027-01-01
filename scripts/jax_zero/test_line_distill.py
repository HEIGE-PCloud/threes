"""Small, offline checks for the five-arm Gen 12 study."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import learn, line_model, rollout, scale_trial, v1
from . import line_distill as study
from . import line_distill_data as data
from . import line_distill_queue as queue
from .test_line_gain import tiny


class DistillationTests(unittest.TestCase):
    def test_full_tree_queue_is_matched_and_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "gen-0012").mkdir()
            (path / "gen-0012/model.npz").write_bytes(b"model")
            summary = {
                "seed": data.EVAL_SEED,
                "games": data.GAMES,
                "means": {},
                "checkpoints": {"v8": hashlib.sha256(b"model").hexdigest()},
            }
            key = queue.FULL_TREE + " minus v8-g12-s256-scaled"
            (path / "paired.json").write_text(
                json.dumps({"paired_difference_and_approx_95pct_interval": {key: {}}})
            )
            with (
                patch.multiple(queue, ROOT=path, OUT=path, SEARCH=path),
                patch.object(queue.subprocess, "run") as run,
            ):
                queue.benchmark_full_tree("test", summary)
                self.assertEqual(run.call_count, 2)
                cmd = run.call_args_list[0].args[0]
                self.assertEqual(
                    cmd[-8:],
                    [
                        "--seed",
                        "812800000",
                        "--games",
                        "2048",
                        "--simulations",
                        "256",
                        "--method",
                        "full-tree",
                    ],
                )
                self.assertIn(
                    "scripts.jax_zero.root_report", run.call_args_list[1].args[0]
                )
                summary["means"][queue.FULL_TREE] = {}
                run.reset_mock()
                queue.benchmark_full_tree("test", summary)
                self.assertEqual(run.call_count, 1)
                with self.assertRaises(ValueError):
                    queue.benchmark_full_tree("test", summary | {"seed": 0})

    def test_queue_requires_complete_results_and_idle_workers(self):
        states = dict.fromkeys(queue.JOBS, "EXITED")
        self.assertTrue(queue.ready(states, queue.EXPECTED))
        with self.assertRaises(RuntimeError):
            queue.ready(states, queue.EXPECTED - {"v8-g12-s256-stratified"})
        states[queue.JOBS[1]] = "RUNNING"
        self.assertFalse(queue.ready(states, queue.EXPECTED))
        states[queue.JOBS[1]] = "FATAL"
        with self.assertRaises(RuntimeError):
            queue.ready(states, queue.EXPECTED)

    def test_targets_and_pairwise_gradient(self):
        q = np.array([[0.75, 0, 0.25, 0]], "f")
        move = np.array([0])
        for name in ("visits", "student"):
            np.testing.assert_array_equal(data.targets(q, move, name), q)
        np.testing.assert_allclose(data.targets(q, move, "sharp"), [[0.9, 0, 0.1, 0]])
        y = data.targets(q, move, "hard")
        np.testing.assert_array_equal(data.targets(q, move, "pairwise"), y)
        np.testing.assert_array_equal(y, [[1, 0, 0, 0]])
        logits = jnp.array([[1.0, 4.0, 3.0, 2.0]])
        loss, grad = jax.value_and_grad(learn.pairwise_policy_loss)(logits, y, q > 0)
        np.testing.assert_allclose(loss, np.logaddexp(0, 2), rtol=1e-6)
        self.assertLess(grad[0, 0], 0)
        self.assertGreater(grad[0, 2], 0)
        np.testing.assert_array_equal(grad[0, [1, 3]], 0)
        self.assertEqual(learn.pairwise_policy_loss(logits, y, y > 0), 0)

    def test_visits_reconstructed_on_student_states(self):
        stream = rollout.start(np.uint32(834100000), 4)
        net = tiny()
        _, events = rollout.chunk(stream, net, 256, 0.995, False, 2, True)
        rows = np.array(events.rows[1])
        expected = rows[:, 26:].copy()
        rows[:, 26:] = 0
        data.label_student(
            net, rows, np.asarray(events.ids[1]), np.ones(4, "i"), lambda *a, **kw: None
        )
        data.check(rows)
        np.testing.assert_array_equal(rows[:, 26:], expected)

    def test_no_replacement_deals_and_ties(self):
        seed = np.uint32(2141)
        net = tiny()
        chunks = data.live_games(net, seed, 4, 0, lambda *a, **kw: None)
        rows, ids, turns = data.sample(chunks, 24, np.random.default_rng(72), seed, 4)
        self.assertTrue((ids >= seed).all() and (ids < seed + 4).all())
        self.assertEqual(len(set(zip(ids, turns, strict=True))), 24)
        q = np.array([[0.5, 0.5, 0, 0], [0, 0.5, 0, 0.5]], "f")
        rows = np.zeros((2, 30), "f")
        rows[:, 26:] = q
        p = np.array([[0.6, 0.3, 0.1, 0], [0, 0.5, 0, 0.5]])
        with patch.object(data.v1_metrics, "scalar_predict", return_value=(p, None)):
            np.testing.assert_array_equal(data.choices(None, rows), [0, 3])
        with self.assertRaises(ValueError):
            data.check(rows + 1)

    def test_agreement_and_mismatches(self):
        q = np.array([[0.6, 0.4, 0, 0], [0, 0.7, 0.3, 0], [0.5, 0.5, 0, 0]], "f")
        before = q.copy()
        before[0] = [0.2, 0.8, 0, 0]
        after = q.copy()
        after[1] = [0, 0.3, 0.7, 0]
        result = study.policy_stats(q, before, after)
        self.assertEqual(result["agreement"], 0.5)
        self.assertEqual(
            (result["unique"], result["adopted"], result["lost"]), (2, 1, 1)
        )

    def test_disjoint_deal_ranges(self):
        groups = [
            set(range(seed, seed + data.GAMES))
            for seed in [data.EVAL_SEED]
            + [data.train_seed(i + 1) for i in range(data.ROUNDS)]
        ]
        groups.append(set(range(data.FINAL_SEED, data.FINAL_SEED + data.FINAL_GAMES)))
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_two_round_study_and_resume(self):
        base = line_model.initialize(
            5,
            depth=6,
            width=4,
            line_hidden=8,
            scalar_score=True,
            discounted_gain=True,
            policy_hidden=4,
            value_hidden=4,
        )
        # Keep the production optimizer, augmentation, persistence, evaluation
        # and label flow. Replace long trajectory collection with two fixtures.
        rows = np.zeros((8, 30), "f")
        rows[:, 0] = 3
        rows[:, 16] = 1
        rows[:, 17:20] = 0.5
        rows[:, 21] = 1
        rows[:, 26:] = [0.75, 0, 0.25, 0]

        def trace(seed):
            yield rows.copy(), np.tile(seed + np.arange(4), 2), np.repeat([0, 1], 4)

        calls = []

        def live(weights, seed, games, simulations, progress):
            calls.append((seed, simulations))
            return trace(seed)

        def teach(net, x, ids, t, progress):
            x[:, 26:] = [0.25, 0, 0.75, 0]

        orig = scale_trial.block

        def step(*args, **kwargs):
            return orig(*args, batch=8, steps=2, **kwargs)

        def play(net, sims, count, report, seed):
            self.assertEqual(sims, 0)
            return np.column_stack(
                [
                    seed + np.arange(count),
                    np.tile([55, 350], count // 2),
                    np.arange(count),
                    np.full(count, 12),
                ]
            )

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.multiple(
                data,
                GAMES=4,
                FINAL_GAMES=6,
                ROWS=8,
                HELD=8,
                ROUNDS=2,
                UPDATES=2,
                archived=lambda _: trace(data.EVAL_SEED),
                live_games=live,
                label_student=teach,
            ),
            patch.object(study.line_benchmark, "load_actor", return_value=base),
            patch.object(study.v1_eval, "play", play),
            patch.multiple(scale_trial, block=step, INTERVAL=2),
        ):
            root = Path(directory)
            out = root / "results"
            out.mkdir()
            v1.save(root / "live.json", {"phase": "Stopped"})
            (root / "STOP").touch()
            for _ in range(2):
                study.experiment(root, None, out, "test", {})
                report = v1.read(out / "report.json")["results"]
                self.assertEqual(len(report), 11)
                for name in data.ARMS:
                    self.assertIn("fresh", report[name + "-4"])
                    self.assertNotIn("fresh", report[name + "-2"])
                    self.assertTrue((out / (name + "-ema.npz")).is_file())
            self.assertEqual(
                calls, [(data.train_seed(i), n) for i in (1, 2) for n in (256, 0)]
            )
            self.assertNotEqual(
                report["visits-2"]["sha256"], report["student-2"]["sha256"]
            )
            with self.assertRaises(ValueError):
                study.experiment(root, None, out, "wrong", {})
