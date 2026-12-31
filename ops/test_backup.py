import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from backup import receive


class Transfers(unittest.TestCase):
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
