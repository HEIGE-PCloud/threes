import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import lab_host


class LabHostTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.proc = self.root / "proc"
        self.cg = self.root / "cgroup"
        self.cg.mkdir()
        (self.proc / "self").mkdir(parents=True)
        self.smi = self.enterContext(
            patch.object(
                lab_host.subprocess,
                "check_output",
                return_value="NVIDIA GeForce RTX 5090, 93, 11776, 32768, 309.50, 575, 2865, 66\n",
            )
        )
        self.enterContext(
            patch.object(
                lab_host.os, "sched_getaffinity", return_value={0, 1, 2, 3}, create=True
            )
        )

    def sampler(self):
        return lab_host.Sampler(self.root, proc=self.proc, cgroup=self.cg)

    def test_history_and_inherited_limits(self):
        folder = self.cg / "jobs/one"
        folder.mkdir(parents=True)
        (self.proc / "self/cgroup").write_text("0::/jobs/one\n")
        (self.proc / "uptime").write_text("202.33 1180.23\n")
        (folder / "cpu.max").write_text("max 100000")
        (folder.parent / "cpu.max").write_text("150000 100000")
        (folder / "memory.max").write_text(str(16 << 30))
        (folder.parent / "memory.max").write_text(str(8 << 30))
        (folder / "memory.current").write_text(str(3 << 30))
        stat = folder / "cpu.stat"
        sampler = self.sampler()
        disk = SimpleNamespace(total=100 << 30, free=23 << 30)
        with (
            patch.object(lab_host.time, "monotonic", side_effect=[1, 3, 4, 6]),
            patch.object(lab_host.shutil, "disk_usage", return_value=disk),
        ):
            samples = []
            for usage in [100, 1500100, 0, 10000000]:
                stat.write_text(f"usage_usec {usage}\nuser_usec 0\n")
                samples.append(sampler.sample())
        self.assertEqual([s["cpu"] for s in samples], [None, 50, None, 100])
        row = samples[-1]
        self.assertEqual(row["cores"], 1.5)
        self.assertEqual((row["ram"], row["ram_total"]), (3, 8))
        self.assertEqual((row["disk"], row["disk_total"]), (23, 100))
        self.assertEqual(row["uptime"], 202.33)
        self.assertEqual(row["gpu_name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual((row["used"], row["total"]), (11.5, 32))
        self.assertEqual((row["gpu"], row["clock"], row["temp"]), (93, 2865, 66))
        self.assertEqual((row["power"], row["limit"]), (309.5, 575))
        json.dumps(samples, allow_nan=False)

    def test_namespace_and_partial_gpu(self):
        (self.proc / "self/cgroup").write_text("0::/\n")
        (self.cg / "cpu.max").write_text("1200000 100000")
        (self.cg / "memory.max").write_text("max")
        (self.proc / "meminfo").write_text("MemTotal: 33554432 kB\n")
        self.smi.return_value = (
            'warning\n"Model, GPU", 0, 0, 1024, N/A, nan, 320, [N/A]\n'
        )
        row = self.sampler().sample()
        self.assertEqual(row["cores"], 4)
        self.assertEqual(row["ram_total"], 32)
        self.assertEqual(row["gpu_name"], "Model, GPU")
        self.assertEqual(row["gpu"], 0)
        self.assertEqual(row["total"], 1)
        for name in ("power", "limit", "temp", "ram", "uptime"):
            self.assertIsNone(row[name])
        json.dumps(row, allow_nan=False)

    def test_missing_probes(self):
        self.smi.side_effect = subprocess.TimeoutExpired("nvidia-smi", 3)
        (self.cg / "cpu.stat").write_text("usage_usec unavailable")
        (self.cg / "memory.current").write_text("inf")
        with patch.object(lab_host.shutil, "disk_usage", side_effect=OSError):
            row = self.sampler().sample()
        self.assertGreater(row.pop("time"), 0)
        self.assertEqual(row.pop("cores"), 4)
        self.assertTrue(all(x is None for x in row.values()))
