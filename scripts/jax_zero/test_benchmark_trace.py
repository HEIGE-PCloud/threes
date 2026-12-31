import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .benchmark_trace import write_trace


class TraceTest(unittest.TestCase):
    def test_strips_finished_lanes_and_rejects_duplicate_ids(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            chunks = root / "chunks"
            chunks.mkdir()
            csv = b"id,moves\n8,1\n9,3\n"
            (root / "games.csv").write_bytes(csv)
            report = {
                "settings": {
                    "seed": 8,
                    "games": 2,
                    "simulations": 4,
                    "exploration_noise": False,
                    "sample_moves": False,
                },
                "positions": 4,
                "csv_sha256": hashlib.sha256(csv).hexdigest(),
            }
            (root / "report.json").write_text(json.dumps(report))
            rows = np.zeros((3, 3, 30), dtype="f")
            rows[:, :, 26:30] = 0.25
            ids = np.tile([8, 9, 10], (3, 1))

            def chunk():
                np.savez(
                    chunks / "000000.npz",
                    rows=rows,
                    ids=ids,
                    rank=ids,
                    points=ids,
                    done=np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1]], bool),
                    lanes=[0, 1, -1],
                )

            chunk()
            buf = io.BytesIO()
            write_trace(root, buf)
            a = np.frombuffer(buf.getvalue(), dtype="<u4").reshape(-1, 35)
            np.testing.assert_array_equal(a[:, :2], [[8, 1], [9, 1], [9, 2], [9, 3]])
            ids[-1, 1] = 8
            chunk()
            with self.assertRaises(AssertionError):
                write_trace(root, io.BytesIO())
