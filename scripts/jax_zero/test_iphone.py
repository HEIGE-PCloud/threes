import argparse
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from . import architecture_trial as trial
from . import game, iphone, v1_eval


class PhoneModelTest(unittest.TestCase):
    def test_phone_search_uses_the_requested_budget(self):
        state = game.opening(jax.random.key(1))
        obs = game.observation(state, game.actions(state.board)[0]).tolist()
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(
                journal=Path(tmp) / "game.jsonl",
                bridge="test-double",
                seed=68,
                simulations=8,
                play=True,
            )
            with (
                patch.object(iphone.subprocess, "Popen") as proc,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                bridge = proc.return_value.__enter__.return_value
                bridge.stdin = io.StringIO()
                bridge.stdout = io.StringIO(
                    f"9 0 {json.dumps(obs)}\nSENT\n9 1 {json.dumps(obs)}\n"
                )
                iphone.run(args, trial.init(v1_eval.NAME, 0), 0.995)
                record = json.loads(args.journal.read_text())
                self.assertEqual(sum(record["visits"]), args.simulations)
                self.assertTrue(record["warmup"])
                self.assertGreater(record["search_ms"], 0)
                self.assertEqual(
                    bridge.stdin.getvalue(), f"LIVE\nMOVE {record['action']}\n"
                )

    def test_published_transformer_and_rejected_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "gen-0001" / "model.npz"
            path.parent.mkdir()
            original = trial.init(v1_eval.NAME, 1)
            trial.save(path, original)
            settings = {
                "architecture": v1_eval.NAME,
                "discount": 0.995,
                "simulations": 256,
            }
            (root / "settings.json").write_text(json.dumps(settings))
            hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
            (path.parent / "hashes.json").write_text(json.dumps(hashes))

            restored, discount = iphone.load_transformer(path)
            self.assertEqual(discount, 0.995)
            jax.tree.map(np.testing.assert_array_equal, original, restored)

            (root / "settings.json").write_text(json.dumps(dict(settings, discount=1)))
            with self.assertRaises(ValueError):
                iphone.load_transformer(path)
            (root / "settings.json").write_text(json.dumps(settings))
            trial.save(path, trial.init(v1_eval.NAME, 2))
            with self.assertRaises(ValueError):
                iphone.load_transformer(path)

    def test_v4_milestones(self):
        from . import line_actor, line_model, line_online

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gen-0031" / "model.npz"
            path.parent.mkdir()
            cfg = {
                "architecture": "swipe-line-v4",
                "discount": 0.995,
                "model": line_online.MODEL,
                "actor": line_actor.settings("baseline", 6),
            }
            trial.save(path, line_model.initialize(0, **line_online.MODEL))
            (path.parent / "hashes.json").write_text(
                json.dumps({"model.npz": hashlib.sha256(path.read_bytes()).hexdigest()})
            )
            meta = Path(tmp) / "settings.json"
            meta.write_text(json.dumps(cfg))
            model, gamma = iphone.load_swipe_v4(path)
            self.assertEqual(gamma, 0.995)
            np.testing.assert_allclose(model.utility, np.array([1, 2, 4, 8]) / 15)
            cfg["actor"]["milestones"] = [0, 0, 0, 1]
            meta.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                iphone.load_swipe_v4(path)
