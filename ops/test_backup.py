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
