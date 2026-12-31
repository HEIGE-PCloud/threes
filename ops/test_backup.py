import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from backup import check_sync_progress, expected_steps, receive


class Transfers(unittest.TestCase):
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
