"""Serve a single existing training run on loopback, without importing JAX."""

import argparse
import json
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def gpu_status():
    fields = "name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=" + fields,
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        name, util, used, total, power, temp = output.strip().split(", ")
        return f"{name.removeprefix('NVIDIA GeForce ')}  ·  {util}% GPU  ·  {float(used) / 1024:.1f}/{float(total) / 1024:.0f} GiB  ·  {float(power):.0f} W  ·  {float(temp):.0f} °C"
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def phase(root, latest, rounds):
    monitor = root / "monitor.json"
    if monitor.exists():
        state = json.loads(monitor.read_text())["phase"]
        if state in ("failed", "stopped"):
            return state.capitalize()
    if rounds is not None and latest >= rounds:
        return "Complete"
    status = Path(str(root) + ".exit")
    if status.exists():
        return "Stopped"
    log = Path(str(root) + ".log")
    if not log.exists():
        return "Waiting for results"
    with log.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 16384))
        lines = f.read().decode(errors="replace").splitlines()
    if time.time() - log.stat().st_mtime > 300:
        return "No progress for 5+ min"
    for line in reversed(lines):
        match = re.match(r"self games=(\d+/\d+)", line)
        if match:
            return "Self-play  ·  " + match[1]
        if line.startswith("generation="):
            if " best=" in line:
                return "Between generations"
            if " validating" in line:
                return "Validating"
            if " training" in line:
                return "Training"
            return "Self-play"
    return "Starting"


def snapshot(root):
    settings = json.loads((root / "settings.json").read_text())
    progress = root / "progress.json"
    p = json.loads(progress.read_text()) if progress.exists() else {"latest": 0}
    history = []
    for i in range(1, p["latest"] + 1):
        file = root / f"gen-{i:04}" / "metrics.json"
        if file.exists():
            history.append(json.loads(file.read_text()))
    return {
        "settings": {
            k: settings.get(k)
            for k in (
                "architecture",
                "parameters",
                "rounds",
                "discount",
                "steps",
                "games",
                "simulations",
                "validation_games",
                "validation_simulations",
                "continuous",
                "forever",
            )
        },
        "progress": p,
        "phase": phase(
            root, p["latest"], None if settings.get("forever") else settings["rounds"]
        ),
        "history": history,
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        host = self.headers.get("Host", "").partition(":")[0]
        if host not in ("localhost", "127.0.0.1"):
            return self.send_error(403)
        route = urlsplit(self.path).path
        if route == "/":
            body = Path(__file__).with_name("dashboard.html").read_bytes()
            mime = "text/html"
        elif route == "/metrics":
            try:
                data = snapshot(self.server.root)
                data["gpu"] = gpu_status()
                body = json.dumps(data, allow_nan=False).encode()
            except (OSError, ValueError, KeyError):
                return self.send_error(503)
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not (args.run / "settings.json").is_file():
        parser.error("choose a run directory containing settings.json")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.root = args.run.resolve()
        print(f"Dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
