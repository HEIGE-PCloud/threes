import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from backup import check_sync_progress, expected_steps, receive, replay_start


class Transfers(unittest.TestCase):
    def test_v7_replay_and_age(self):
        cfg = {
            "architecture": "swipe-line-v7",
            "steps": 12000,
            "games": 2048,
            "extra": 21,
            "window": 20,
            "actor": {"scale": 1594323},
            "model": {"policy_hidden": 64, "value_hidden": 128, "scalar_score": True},
            "parameters": 1025570,
            "discount": 1.0,
            "score_loss": "mse",
        }
        self.assertEqual(expected_steps(cfg, 20), 624000)
        self.assertEqual(
            [replay_start(cfg, i) for i in (0, 1, 19, 20, 21)], [0, 0, 0, 1, 2]
        )
        for bad in ({"window": 4}, {"games": 4096}, {"parameters": 994786}):
            with self.assertRaises(ValueError):
                expected_steps(cfg | bad, 1)
        gain = cfg | {
            "architecture": "swipe-line-v8",
            "discount": 0.995,
            "actor": {
                "value": "discounted_gain",
                "floor": 25000,
                "scale": "board_score_plus_floor",
                "discount": 0.995,
            },
            "model": cfg["model"] | {"discounted_gain": True},
        }
        self.assertEqual(expected_steps(gain, 20), 624000)
        v9 = gain | {
            "architecture": "swipe-line-v9",
            "scaled_after": 12,
            "actor": gain["actor"]
            | {"search": {"tree": "root-scaled", "simulations": 256}},
        }
        self.assertEqual(expected_steps(v9, 12), 528000)
        self.assertEqual(expected_steps(v9, 13), 540000)
        with self.assertRaises(ValueError):
            expected_steps(v9 | {"actor": gain["actor"]}, 13)
        with self.assertRaises(ValueError):
            expected_steps(v9, 11)
        for bad in (
            {"discount": 1.0},
            {"model": cfg["model"]},
            {"actor": cfg["actor"]},
        ):
            with self.assertRaises(ValueError):
                expected_steps(gain | bad, 1)

    def test_v6_without_parent(self):
        cfg = {
            "architecture": "swipe-line-v6",
            "steps": 12000,
            "games": 4096,
            "extra": 42,
            "window": 4,
            "actor": {"scale": 1594323},
            "discount": 1.0,
            "score_loss": "mse",
        }
        self.assertEqual(
            [expected_steps(cfg, i) for i in [0, 1, 4]], [384000, 396000, 432000]
        )
        self.assertEqual([replay_start(cfg, i) for i in [0, 1, 4, 5]], [0, 0, 1, 2])
        with self.assertRaises(ValueError):
            expected_steps(cfg | {"discount": 0.995}, 0)

    def test_v5_backup_spans_transition(self):
        cfg = {
            "architecture": "swipe-line-v5",
            "steps": 12000,
            "switch_after": 20,
            "group_switch_after": 31,
            "games": 4096,
            "extra": 42,
            "window": 4,
        }
        self.assertEqual(expected_steps(cfg, 31), 1476000)
        self.assertEqual(expected_steps(cfg, 32), 1488000)
        self.assertEqual(
            [replay_start(cfg, i) for i in range(31, 37)], [24, 26, 28, 30, 32, 33]
        )
        with self.assertRaises(ValueError):
            expected_steps(cfg | {"games": 2048}, 32)

    def test_v4_continuation(self):
        cfg = {"architecture": "swipe-line-v4", "switch_after": 20, "steps": 12000}
        self.assertEqual(expected_steps(cfg, 20), 1344000)
        self.assertEqual(expected_steps(cfg, 21), 1356000)
        self.assertEqual(expected_steps(cfg, 22), 1368000)
        with self.assertRaises(ValueError):
            expected_steps(cfg | {"steps": 48000}, 21)
        self.assertEqual(expected_steps({"architecture": "swipe-line-v2"}, 21), 1392000)

    def test_atomic_receiver(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            row = ["gen-0001/model.npz", 3, hashlib.sha256(b"abc").hexdigest()]

            def stream(data):
                return io.BytesIO(
                    b"[1,0]\n" + json.dumps(row).encode() + b"\n" + data + b"null\n"
                )

            self.assertEqual(receive(stream(b"abc"), base), (1, 0))
            with self.assertRaises(OSError):
                receive(stream(b"bad"), base)
            self.assertEqual((base / row[0]).read_bytes(), b"abc")
            row[0] = "../escape"
            with self.assertRaises(ValueError):
                receive(stream(b"abc"), base)

    def test_variable_updates(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            zero = base / "gen-0000"
            zero.mkdir()
            (zero / "fixed.npy").write_bytes(b"probe")
            (zero / "hashes.json").write_text(
                json.dumps({"fixed.npy": hashlib.sha256(b"probe").hexdigest()})
            )
            settings = {
                "games": 4096,
                "train_batch": 2048,
                "epochs": 2,
                "initial_age": 384000,
            }
            for i, positions in enumerate((6144, 6145), 1):
                folder = base / f"gen-{i:04}"
                folder.mkdir()
                record = {
                    "epochs": 2,
                    "updates": 4 + 2 * i,
                    "self_play": {
                        "positions": positions,
                        "games": 4096,
                        "first_version": i - 1,
                        "last_version": i - 1,
                    },
                }
                (folder / "metrics.json").write_text(json.dumps(record))
            progress = {"steps": 384014, "latest": 2, "positions": 12289, "games": 8192}
            check_sync_progress(base, settings, 2, progress)
            progress["steps"] -= 1
            with self.assertRaises(ValueError):
                check_sync_progress(base, settings, 2, progress)

    def test_swipe_incremental_recovery(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as d:
            source, target = Path(d) / "run", Path(d) / "mac"
            source.mkdir()
            (source / "settings.json").write_text('{"architecture":"swipe-line-v1"}')
            (source / "actor.json").write_text("{}")
            for g in range(3):
                p = source / f"gen-{g:04}"
                p.mkdir()
                (source / "progress.json").write_text(json.dumps({"latest": g}))
                (p / "stream.zst").write_bytes(bytes([g]))
                if g:
                    (p / "replay.zst").write_bytes(bytes([g]))
                (p / "hashes.json").write_text(
                    json.dumps(
                        {
                            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                            for f in p.iterdir()
                        }
                    )
                )
                result = subprocess.check_output(
                    [
                        sys.executable,
                        str(Path(__file__).resolve().with_name("backup.py")),
                        "send",
                        str(g - 1),
                        str(g - 1),
                    ],
                    cwd=d,
                )
                self.assertEqual(receive(io.BytesIO(result), target), (g, g))
                self.assertEqual(
                    (target / p.name / "stream.zst").read_bytes(), bytes([g])
                )
                if g:
                    self.assertEqual(
                        (target / p.name / "replay.zst").read_bytes(), bytes([g])
                    )
            self.assertTrue((target / "actor.json").is_file())
