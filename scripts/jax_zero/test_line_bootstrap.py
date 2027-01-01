import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import line_bootstrap as seed


class BootstrapTests(unittest.TestCase):
    def test_384_visit_rounding(self):
        # Gen 38, with the GPU's rounded reciprocal of 384.
        ep = np.array([[10, 1, 20, 13, 31, 37, 0]])
        row = np.zeros((1, 34), "f")
        row[0, 0] = 13
        row[0, 30:33] = [13, 1, 20]
        visits = np.array([1, 353, 28, 2], dtype="f")
        row[0, 26:30] = visits * np.float32(1 / 384)
        self.assertGreater(row[0, 26:30].sum(), 1)
        seed.check_rows(row, ep)
        for delta in (-1 / 384, 1 / 384, 1e-6):
            bad = row.copy()
            bad[0, 27] += delta
            with self.assertRaisesRegex(ValueError, "invalid search policy"):
                seed.check_rows(bad, ep)
        row[0, 22] = -1000
        with self.assertRaisesRegex(ValueError, "invalid search policy"):
            seed.check_rows(row, ep)

    def test_split_and_policy_checks(self):
        ep = np.array([[10, 2, 20, 6, 1, 2, 0], [11, 1, 50, 8, 2, 2, 1]])
        seen = set()
        info = seed.describe(ep, 3, seen, 1, 1)
        self.assertEqual(info["train"]["positions"], 2)
        self.assertEqual(info["held"]["positions"], 1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            seed.describe(ep, 3, seen, 1, 1)
        with self.assertRaisesRegex(ValueError, "metadata"):
            seed.describe(ep, 2, set(), 1, 1)
        rows = np.zeros((2, 34), "f")
        rows[:, 26] = 1
        rows[:, 30] = 6
        rows[:, 31] = [2, 1]
        rows[:, 32] = 20
        seed.check_rows(rows, ep[:1])
        for col, value in [
            (31, 1),
            (30, 7),
            (32, 19),
            (26, 0.5),
            (22, -1000),
            (1, np.nan),
            (0, 1.5),
        ]:
            bad = rows.copy()
            bad[0, col] = value
            with self.assertRaises(ValueError):
                seed.check_rows(bad, ep[:1])

    @unittest.skipUnless(shutil.which("zstd"), "zstd is required for replay")
    def test_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            dest = Path(tmp) / "new"
            seed.save(
                source / "settings.json",
                {
                    "commit": "fixture",
                    "architecture": "transformer-268k",
                    "window": 20,
                    "games": 2048,
                    "extra": 21,
                    "discount": 0.995,
                    "simulations": 256,
                    "batch": 8192,
                },
            )
            seed.save(source / "progress.json", {"latest": 34})
            for gen in range(15, 35):
                folder = source / f"gen-{gen:04d}"
                folder.mkdir()
                ep = np.zeros((2069, 7), dtype=np.int64)
                ep[:, 0] = gen * 3000 + np.arange(2069)
                ep[:, 1:4] = [1, 200, 8]
                ep[:21, 6] = 1
                ep[:21, 2] = 900
                np.save(folder / "episodes.npy", ep)
                f = io.BytesIO()
                for group in (0, 1):
                    part = ep[ep[:, 6] == group]
                    rows = np.zeros((len(part), 34), "f")
                    rows[:, 0] = gen % 15
                    rows[:, 26] = 1
                    rows[:, 30:32] = [8, 1]
                    rows[:, 32] = part[:, 2]
                    np.save(f, rows)
                (folder / "replay.zst").write_bytes(
                    subprocess.check_output(["zstd", "-qc"], input=f.getvalue())
                )
                seed.save(
                    folder / "metrics.json",
                    {
                        "generation": gen,
                        "self_play": {
                            "games": 2048,
                            "positions": 2048,
                            "wins": 0,
                            "reached": [0] * 4,
                        },
                    },
                )
                seed.save(
                    folder / "hashes.json",
                    {f.name: seed.digest(f) for f in folder.iterdir()},
                )
            seed.save(folder / "progress.json", {"latest": 34})
            manifest = seed.prepare(source, dest)
            self.assertEqual(manifest["first"], 15)
            with self.assertRaises(FileExistsError):
                seed.prepare(source, dest)
            self.assertEqual(seed.load(dest, pack=False), manifest)
            (boards, other), edges, held = seed.load(dest)
            self.assertEqual(boards.shape, (40960, 16))
            self.assertEqual((edges[15], edges[35]), (0, 40960))
            self.assertTrue((other[:, 16] == 200).all())
            self.assertEqual(held.shape, (420, 34))
            self.assertTrue((held[:, 32] == 900).all())
            self.assertFalse((dest / "gen-0034/metrics.json").exists())
            (dest / "gen-0015/replay.zst").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "checksum"):
                seed.load(dest, pack=False)
