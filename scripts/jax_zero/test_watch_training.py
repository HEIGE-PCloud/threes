import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from . import __main__ as cli
from . import network
from . import watch_training as watch


def row(i):
    return {
        "generation": i,
        "validation": {
            "mean_score": 1000,
            "mean_moves": 100,
            "median_score": 900,
            "seed": 300,
            "simulations": 0,
            "games": 2,
            "wins": 0,
        },
        "self_play": {
            "mean_score": 10000,
            "median_score": 8000,
            "mean_moves": 300,
            "reached": [1, 0, 0, 0],
            "games": 2,
            "simulations": 1,
            "wins": 0,
        },
    }


class WatchTest(unittest.TestCase):
    def test_validation_progress_without_replay(self):
        rows = np.zeros((1, 34), dtype=np.float32)
        rows[0, 30] = 12
        rows[0, 32] = 1234
        with patch("builtins.print") as log:
            metrics = cli.record(None, [rows] * 512, 512, 0, 0.995, time.perf_counter())
        self.assertTrue(log.call_args.args[0].startswith("validation games=512/512 "))
        self.assertEqual(metrics["reached"], [512, 0, 0, 0])
        self.assertEqual(metrics["mean_score"], 1234)

    def test_primary_and_tail_signals(self):
        rows = [row(i) for i in range(36)]
        self.assertTrue(watch.trend(rows)["plateau"])
        rows[-1]["validation"]["mean_score"] += 2
        self.assertEqual(watch.trend(rows)["improving"], ["validation"])
        rows[-1] = row(35)
        rows[-1]["self_play"]["reached"][2] = 1
        self.assertEqual(watch.trend(rows)["improving"], ["6144"])
        rows[-1]["self_play"]["wins"] = 2
        self.assertIn("wins", watch.trend(rows)["improving"])
        rows[-1]["validation"]["mean_score"] = float("nan")
        with self.assertRaises(ValueError):
            watch.trend(rows)

    def test_bad_exit_and_stop(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "run"
            root.mkdir()
            cli.write(root / "progress.json", {"latest": 128})
            with patch.object(watch, "review", return_value={}):
                for code, target in ((1, 128), (0, 129)):
                    Path(str(root) + ".exit").write_text(str(code))
                    with self.assertRaises(RuntimeError):
                        watch.wait_for_exit(root, {"rounds": target})
                (root / "STOP_AFTER_GENERATION").touch()
                with self.assertRaises(InterruptedError):
                    watch.wait_for_exit(root, {"rounds": 128})

    def test_handoff_and_successor(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "run"
            root.mkdir()
            args = SimpleNamespace(
                output=root,
                seed=2000,
                continuous=True,
                batch=2,
                games=2,
                steps=2,
                train_batch=8,
                prune_replay=True,
                architecture="cnn",
                discount=0.995,
                chunk=8,
                simulations=1,
                validation_games=2,
                validation_simulations=0,
                validation_seed=300,
                window=2,
                rounds=3,
            )
            cli.write(root / "settings.json", vars(args))
            w = network.initialize(9)
            with cli.actor.Actor(args, w, 0, 0.995, 6) as producer:
                cli.generations(
                    args,
                    w,
                    0.995,
                    {"latest": 0, "steps": 0, "games": 0},
                    None,
                    cli.learn.Window(4),
                    producer,
                )
            read = watch.read
            scratch = Path(d) / "scratch"
            scratch.mkdir()
            with (
                patch.object(watch, "SPAN", 2),
                patch.object(watch, "BLOCK", 3),
                patch.object(
                    watch,
                    "review",
                    side_effect=[
                        {"plateau": False},
                        {"plateau": True},
                        {"plateau": True},
                    ],
                ),
                patch.object(watch.tempfile, "mkdtemp", return_value=str(scratch)),
                patch.object(
                    watch.shutil,
                    "disk_usage",
                    return_value=SimpleNamespace(free=32 * 2**30),
                ),
            ):
                p = watch.extend(
                    root, read(root / "settings.json"), read(root / "progress.json")
                )
                self.assertEqual((p["latest"], p["steps"], p["games"]), (11, 22, 22))
                self.assertTrue((root / "gen-0010/validation.bin").exists())
                self.assertFalse((root / "gen-0011/validation.bin").exists())
                cfg = read(root / "settings.json")
                p = watch.extend(root, cfg, p, fraction=0.2)
                self.assertEqual(p["latest"], 16)
                self.assertEqual(len(list(scratch.glob("*.bin"))), 2)
                self.assertEqual(len(list(root.glob("gen-*/self.bin"))), 2)
                self.assertEqual(read(root / "progress.json")["latest"], 11)
                self.assertTrue((root / "successor/gen-0016/self.bin").is_file())
                ids = np.concatenate(
                    [np.load(f)[:, 0] for f in root.rglob("episodes.npy")]
                )
                self.assertEqual(len(np.unique(ids)), 32)

    def test_forever_ignores_plateau_and_stops_after_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = {
                "continuous": True,
                "prune_replay": True,
                "validation_simulations": 0,
                "seed": 1,
                "games": 2,
                "batch": 2,
                "chunk": 1,
                "discount": 0.995,
            }
            cli.write(root / "settings.json", cfg)
            cli.write(root / "monitor.json", {"phase": "stopped"})
            cli.write(root / "progress.json", {"latest": 100})
            targets = []

            def cycle(args, *unused, after_cycle):
                targets.append(args.rounds)
                i = args.rounds if len(targets) == 1 else targets[0] + 1
                cli.write(root / "progress.json", {"latest": i})
                if len(targets) >= 2:
                    (root / "STOP_AFTER_GENERATION").touch()
                after_cycle(row(i))
                return (), None

            with (
                patch.object(jax, "default_backend", return_value="gpu"),
                patch.object(watch, "restore", return_value=((), None, None)),
                patch.object(watch.actor, "Actor") as actor,
                patch.object(watch, "review", return_value={"plateau": True}),
                patch.object(cli, "generations", side_effect=cycle),
                self.assertRaisesRegex(InterruptedError, "stop requested"),
            ):
                watch.supervise(root, False, forever=True)
            actor.assert_called_once()
            self.assertEqual(targets, [148, 184])
            self.assertTrue(watch.read(root / "settings.json")["forever"])
            self.assertTrue(watch.read(root / "review-148.json")["plateau"])
            self.assertEqual(watch.read(root / "progress.json")["latest"], 149)
            self.assertFalse((root / "successor").exists())

    def test_choose_rate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "gen-0002").mkdir()
            cli.write(root / "gen-0002/metrics.json", {"learning_rate": 0.0002})
            cfg = {
                "steps": 1000,
                "train_batch": 2048,
                "seed": 123,
                "games": 2,
                "window": 2,
            }

            def sample(*a):
                return jax.device_put(tuple(np.zeros(1) for _ in range(3))), None

            scores = np.column_stack((np.arange(40000000, 40002048), np.zeros(2048)))
            with (
                patch.object(network, "load", return_value=((), 0.995)),
                patch.object(watch.budget, "load_replay", sample),
                patch.object(
                    watch.budget, "block", return_value=(((), (), ()), np.zeros(1))
                ),
                patch.object(watch.budget, "evaluate", return_value=np.zeros((12, 5))),
                patch.object(watch.budget, "greedy", return_value=scores),
            ):
                self.assertEqual(watch.select_rate(root, 3, cfg), 0.2)
