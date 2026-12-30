"""Read-only, loopback-only training monitor. No JAX or CUDA imports."""

import argparse
import fcntl
import gzip
import json
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def hardware(root):
    result = {
        "time": time.time(),
        "disk": round(shutil.disk_usage(root).free / 2**30, 2),
    }
    try:
        base = Path("/sys/fs/cgroup")
        values = dict(
            line.split() for line in (base / "cpu.stat").read_text().splitlines()
        )
        result.update(
            cpu_us=int(values["usage_usec"]),
            ram=round(int((base / "memory.current").read_text()) / 2**30, 2),
        )
    except (OSError, ValueError, KeyError):
        pass
    try:
        names = "utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,power.limit"
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=" + names,
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
            text=True,
        )
        for key, value in zip(
            ["gpu", "used", "total", "power", "temp", "clock", "limit"], data.split(",")
        ):
            try:
                result[key] = float(value)
            except ValueError:
                continue
    except (OSError, subprocess.SubprocessError):
        pass
    return result


def collect(root, history):
    file = root / "hardware.jsonl"
    if file.exists():
        for line in file.read_text().splitlines()[-history.maxlen :]:
            try:
                history.append(json.loads(line))
            except ValueError:
                continue
    while True:
        try:
            x = hardware(root)
            if history and "cpu_us" in history[-1] and "cpu_us" in x:
                x["cores"] = round(
                    (x["cpu_us"] - history[-1]["cpu_us"])
                    / 1e6
                    / max(0.1, x["time"] - history[-1]["time"]),
                    2,
                )
            history.append(x)
            if file.exists() and file.stat().st_size > 8_000_000:
                file.replace(file.with_suffix(".prev"))
            with file.open("a") as f:
                print(json.dumps(x), file=f)
        except OSError as exc:
            print(exc, flush=True)
        time.sleep(10)


@lru_cache(maxsize=5000)
def row(path):
    data = read(path)
    if data:
        curve = data.pop("curve", [])
        if curve:
            data["norm"] = sum(x["norm"] for x in curve) / len(curve)
            data["clipped"] = sum(x["clipped"] for x in curve) / len(curve)
    return data


def metrics(root):
    progress = read(root / "progress.json", {"latest": -1})
    return [
        row(root / f"gen-{i:04}" / "metrics.json")
        for i in range(progress["latest"] + 1)
    ]


@lru_cache(maxsize=4)
def recent(root, g):
    if g < 1:
        return {}
    import numpy as np

    ranks = []
    for i in range(max(1, g - 24), g + 1):
        games = np.load(root / f"gen-{i:04}" / "episodes.npy", allow_pickle=False)
        ranks.extend(games[games[:, 6] == 0, 3].tolist())
    return {
        str(n): {"count": min(len(ranks), n), "wins": ranks[-n:].count(15)}
        for n in (10000, 50000)
    }


def locked(path):
    if not path.exists():
        return None
    with path.open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def snapshot(root, history):
    live = read(root / "live.json", {})
    fail = read(root / "failure.json", {})
    if fail.get("time", 0) > live.get("time", 0):
        live.update(phase="Failed", error=fail["error"][:200])
    active = locked(root / "trainer.lock")
    if active is False and live.get("phase") != "Failed":
        live["phase"] = "Stopped"
    progress = read(root / "progress.json", {})
    scales = []
    for path in sorted((root / "scaling").glob("*/search-*.json")):
        scales.append(read(path) | {"generation": int(path.parent.name)})
    benchmark = None
    for lock in (root / "scaling").glob("*/benchmark.lock"):
        if locked(lock):
            benchmark = read(lock.parent / "live.json", {}) | {
                "generation": int(lock.parent.name)
            }
            break
    return {
        "settings": read(root / "settings.json", {}),
        "progress": progress,
        "recent": recent(root, progress.get("latest", -1)),
        "active": active,
        "history": metrics(root),
        "live": live,
        "backup": read(root / "backup.json", {}),
        "hardware": list(history),
        "now": time.time(),
        "scaling": scales,
        "benchmark": benchmark,
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host", "").partition(":")[0] not in (
            "localhost",
            "127.0.0.1",
        ):
            return self.send_error(403)
        route = urlsplit(self.path).path
        root = self.server.root
        mime = "application/json"
        try:
            if route == "/":
                body = Path(__file__).with_name("v1.html").read_bytes()
                mime = "text/html"
            else:
                if route == "/metrics":
                    data = snapshot(root, self.server.history)
                elif route == "/cnn":
                    data = self.server.cnn
                elif re.fullmatch(r"/curve/[0-9]{1,8}", route):
                    g = int(route.split("/")[-1])
                    data = read(root / f"gen-{g:04}" / "metrics.json", {}).get(
                        "curve", []
                    )
                else:
                    return self.send_error(404)
                body = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        except (OSError, ValueError, KeyError):
            return self.send_error(503)
        self.send_response(200)
        if len(body) > 2000 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, compresslevel=2)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--cnn", type=Path)
    p.add_argument("--legacy", type=Path)
    a = p.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", a.port), Handler) as server:
        server.root = a.run
        server.history = deque(maxlen=720)
        server.cnn = {}
        if a.cnn:
            server.cnn["CNN 134K"] = [x for x in metrics(a.cnn) if x]
        if a.legacy:
            server.cnn["CNN 67K"] = read(a.legacy, [])
        threading.Thread(
            target=collect, args=(a.run, server.history), daemon=True
        ).start()
        server.serve_forever()
