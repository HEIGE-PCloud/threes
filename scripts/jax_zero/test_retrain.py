"""A controlled replay experiment should reproduce its source at equal windows."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import __main__ as cli
from . import network


class RetrainTest(unittest.TestCase):
    def test_replay_matches_online_updates_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "stream"
            # Use a nonzero offset, like a fixed-to-streaming handoff.
            args = SimpleNamespace(
                command="train",
                continuous=True,
                output=source,
                previous={"latest": 3, "games": 12, "steps": 6},
                rounds=6,
                games=4,
                batch=4,
                chunk=8,
                steps=2,
                train_batch=8,
                seed=123456,
                simulations=1,
                window=2,
                prune_replay=False,
                validation_seed=300,
                validation_games=4,
                validation_simulations=1,
            )
            source.mkdir()
            cli.write(source / "settings.json", vars(args))
            weights = network.initialize(123)
            with cli.actor.Actor(args, weights, 3, 0.98, 12) as producer:
                cli.generations(
                    args,
                    weights,
                    0.98,
                    args.previous,
                    None,
                    cli.learn.Window(8),
                    producer,
                )

            def compare(window):
                output = root / f"trial-{window}"
                trial = SimpleNamespace(
                    source=source, output=output, start=4, end=6, window=window
                )
                with patch.object(cli.actor, "Actor", side_effect=AssertionError):
                    cli.retrain(trial)
                return output

            repeat = compare(2)
            recent = compare(1)
            for i in (5, 6):
                name = f"gen-{i:04}"
                for file in ("model.npz", "validation.bin"):
                    self.assertEqual(
                        (source / name / file).read_bytes(),
                        (repeat / name / file).read_bytes(),
                    )
                old = json.loads((source / name / "metrics.json").read_text())
                new = json.loads((recent / name / "metrics.json").read_text())
                self.assertEqual(new["baseline_validation"], old["validation"])
                self.assertEqual(new["training_seed"], args.seed + (i - 4) * 4)
                self.assertEqual(new["replay_rows"], old["self_play"]["positions"])
                self.assertLess(new["replay_rows"], old["replay_rows"])
            with self.assertRaisesRegex(ValueError, "full windows"):
                compare(3)
            (source / "gen-0004" / "self.bin").unlink()
            with self.assertRaisesRegex(ValueError, "missing or inconsistent"):
                compare(2)
