"""Read-only Linux metrics for the experiment dashboard, without CUDA imports.

CPU is the current cgroup's usage relative to its effective CPU allocation.
RAM includes the cgroup's file cache. Uptime is the kernel's, independent of
the age of this dashboard process. Disk and all memory values are in GiB.
"""

import csv
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

_GIB = 1 << 30
_GPU = {
    "gpu_name": "name",
    "gpu": "utilization.gpu",
    "used": "memory.used",
    "total": "memory.total",
    "power": "power.draw",
    "limit": "power.limit",
    "clock": "clocks.sm",
    "temp": "temperature.gpu",
}


def _read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def _number(text, divisor=1):
    try:
        value = float(text) / divisor
    except ValueError:
        return None
    return round(value, 3) if math.isfinite(value) and value >= 0 else None


def _gpu():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=" + ",".join(_GPU.values()),
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for row in csv.reader(out.splitlines(), skipinitialspace=True):
            if len(row) != len(_GPU):
                continue
            fields = dict(zip(_GPU, row))
            name = fields.pop("gpu_name").strip()
            result = {"gpu_name": None if name in ("", "N/A", "[N/A]") else name}
            for key, field in fields.items():
                result[key] = _number(field, 1024 if key in ("used", "total") else 1)
            return result
    except (OSError, subprocess.SubprocessError, UnicodeError, csv.Error):
        pass
    return dict.fromkeys(_GPU)


def _hierarchy(proc, mount):
    # Inside a private cgroup namespace the process usually sees 0::/.
    # On a shared host, also honor the limits of a nested group's ancestors.
    leaf = mount
    for line in _read(proc / "self/cgroup").splitlines():
        if line.startswith("0::/"):
            path = Path(line[4:])
            if (
                not path.is_absolute()
                and ".." not in path.parts
                and (mount / path).is_dir()
            ):
                leaf = mount / path
            break
    yield leaf
    while leaf != mount:
        leaf = leaf.parent
        yield leaf


def _limits(groups, proc):
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count()
    memory = None
    for folder in groups:
        cpu = _read(folder / "cpu.max").split()
        if len(cpu) == 2 and all(x.isdecimal() and int(x) > 0 for x in cpu):
            quota = int(cpu[0]) / int(cpu[1])
            cores = min(cores, quota) if cores else quota
        limit = _read(folder / "memory.max")
        if limit.isdecimal():
            memory = int(limit) if memory is None else min(memory, int(limit))
    # Fully unlimited groups share the machine's physical RAM.
    if memory is None:
        for line in _read(proc / "meminfo").splitlines():
            fields = line.split()
            if len(fields) == 3 and fields[0] == "MemTotal:" and fields[1].isdecimal():
                memory = int(fields[1]) * 1024
                break
    return cores, None if memory is None else round(memory / _GIB, 3)


class Sampler:
    def __init__(self, root, *, proc="/proc", cgroup="/sys/fs/cgroup"):
        self.root = Path(root)
        self.proc = Path(proc)
        self.groups = tuple(_hierarchy(self.proc, Path(cgroup)))
        self.previous = None

    def _cpu(self, cores):
        stat = _read(self.groups[0] / "cpu.stat")
        for line in stat.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0] == "usage_usec" and fields[1].isdecimal():
                now, usage = time.monotonic(), int(fields[1])
                last = self.previous
                self.previous = (now, usage, cores)
                if (
                    last
                    and cores
                    and cores == last[2]
                    and now > last[0]
                    and usage >= last[1]
                ):
                    capacity = (now - last[0]) * 1e6 * cores
                    return round(min(100.0, 100 * (usage - last[1]) / capacity), 2)
                return None
        self.previous = None
        return None

    def sample(self):
        cores, ram_total = _limits(self.groups, self.proc)
        uptime = _read(self.proc / "uptime").split()
        result = {
            "time": time.time(),
            "uptime": _number(uptime[0]) if uptime else None,
            "cpu": self._cpu(cores),
            "cores": cores,
            "ram": _number(_read(self.groups[0] / "memory.current"), _GIB),
            "ram_total": ram_total,
            "disk": None,
            "disk_total": None,
        }
        try:
            disk = shutil.disk_usage(self.root)
            result.update(
                disk=round(disk.free / _GIB, 3), disk_total=round(disk.total / _GIB, 3)
            )
        except OSError:
            pass
        return result | _gpu()
