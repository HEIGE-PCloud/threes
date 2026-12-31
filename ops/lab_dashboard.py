"""Serve the 5090 lab monitor on the Mac, with a private SSH feed and local cache."""

import argparse
import gzip
import ipaddress
import json
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).resolve().parent


class Feed:
    def __init__(self, cache):
        self.cache = cache
        try:
            last = json.loads(cache.read_text())
            if not isinstance(last, dict) or not isinstance(last.get("history"), list):
                last = {}
            json.dumps(last, allow_nan=False)
        except (ValueError, OSError):
            last = {}
        self.history = deque(last.pop("history", []), maxlen=720)
        self.latest = last
        self.lock = threading.Lock()

    def publish(self, msg):
        if not isinstance(msg, dict) or not isinstance(msg.get("sample"), dict):
            return
        # Reject malformed numeric samples before mutating the rolling history.
        json.dumps(msg, allow_nan=False)
        msg["received"] = time.time()
        with self.lock:
            self.history.append(msg.pop("sample"))
            self.latest = msg
        tmp = self.cache.with_suffix(".tmp")
        tmp.write_bytes(self.encode())
        tmp.replace(self.cache)
        for job in msg.get("jobs", []):
            if not isinstance(job, dict) or job.get("state") != "complete":
                continue
            number = str(job.get("id", ""))
            if not number.isdecimal() or not job.get("report"):
                continue
            dest = self.cache.parent / f"experiment-{number}.json"
            if not dest.exists():
                temp = dest.with_suffix(".tmp")
                temp.write_text(json.dumps(job["report"], indent=2) + "\n")
                temp.replace(dest)

    def encode(self):
        with self.lock:
            snapshot = dict(self.latest, history=list(self.history), served=time.time())
        return json.dumps(snapshot, separators=(",", ":"), allow_nan=False).encode()

    def follow(self, args):
        command = [
            "/usr/bin/ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ServerAliveInterval=12",
            "-o",
            "ServerAliveCountMax=2",
            "-o",
            "ConnectTimeout=10",
            "-i",
            str(args.key),
            "-p",
            str(args.ssh_port),
            args.host,
            "cd /workspace/swipe-line-v6 && exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_feed"
            if args.swipe_v6
            else "cd /workspace/swipe-line-v5 && exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_feed"
            if args.swipe_v5
            else "cd /workspace/swipe-line-v4 && exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_feed"
            if args.swipe_v4
            else "cd /workspace/swipe-line-v3 && exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_feed"
            if args.swipe_v3
            else "cd /workspace/swipe-line-v2 && exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_feed"
            if args.swipe_v2
            else "cd /workspace/swipe-line-v1 && exec ../threes-lab/.venv/bin/python -Bu -m scripts.jax_zero.line_feed"
            if args.swipe
            else "cd /workspace/threes-lab && exec /usr/bin/python3 -Bu -m scripts.jax_zero.lab_feed results",
        ]
        while True:
            try:
                with subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
                ) as proc:
                    for line in proc.stdout:
                        try:
                            self.publish(json.loads(line))
                        except (ValueError, OSError):
                            continue
            except OSError:
                pass
            time.sleep(10)


class Server(ThreadingHTTPServer):
    allow_reuse_address = True

    def verify_request(self, request, addr):
        origin = ipaddress.ip_address(addr[0])
        return origin.is_loopback or (self.lan is not None and origin in self.lan)


class Page(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def do_GET(self):
        allowed = ("localhost", self.connection.getsockname()[0])
        if self.headers.get("Host") not in {
            f"{x}:{self.server.server_port}" for x in allowed
        }:
            return self.send_error(403)
        if self.path == "/":
            body = (
                BASE
                / ("swipe.html" if getattr(self.server, "swipe", False) else "lab.html")
            ).read_bytes()
            kind = "text/html"
        elif self.path == "/transformer-archive":
            page = BASE / "transformer-archive.html"
            if not page.is_file() or page.is_symlink():
                return self.send_error(404)
            body = page.read_bytes()
            kind = "text/html"
        elif self.path == "/metrics":
            body = self.server.feed.encode()
            kind = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        if "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, compresslevel=3)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--ssh-port", type=int, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--swipe", action="store_true")
    parser.add_argument("--swipe-v2", action="store_true")
    parser.add_argument("--swipe-v3", action="store_true")
    parser.add_argument("--swipe-v4", action="store_true")
    parser.add_argument("--swipe-v5", action="store_true")
    parser.add_argument("--swipe-v6", action="store_true")
    parser.add_argument("--lan", type=ipaddress.ip_network)
    parser.add_argument("--cache", type=Path, default=BASE / "latest.json")
    args = parser.parse_args()
    if args.lan and (not args.lan.is_private or args.lan.version != 4):
        parser.error("use a private IPv4 LAN")
    feed = Feed(args.cache)
    with Server(("0.0.0.0" if args.lan else "127.0.0.1", args.port), Page) as server:
        server.swipe = (
            args.swipe
            or args.swipe_v2
            or args.swipe_v3
            or args.swipe_v4
            or args.swipe_v5
            or args.swipe_v6
        )
        server.lan = args.lan
        server.feed = feed
        threading.Thread(target=feed.follow, args=(args,), daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
