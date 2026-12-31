"""Stream read-only trainer metrics over SSH without importing the GPU runtime."""

import json
import time
from pathlib import Path

from . import v1_monitor as monitor


def snapshot(root, previous):
    result = monitor.snapshot(root, [])
    sample = monitor.hardware(root)
    if previous and "cpu_us" in previous and "cpu_us" in sample:
        sample["cores"] = round(
            (sample["cpu_us"] - previous["cpu_us"])
            / 1e6
            / max(0.1, sample["time"] - previous["time"]),
            2,
        )
    result["sample"] = sample
    result["generations"] = result.pop("history")
    latest = result["progress"].get("latest", -1)
    result["curve"] = monitor.read(root / f"gen-{latest:04}/metrics.json", {}).get(
        "curve", []
    )
    study = root.resolve().parents[1] / "swipe-million/results"
    live = monitor.read(study / "live.json")
    if live:
        report = monitor.read(study / "report.json", {})
        result["offline"] = {
            "live": live,
            "active": monitor.locked(study / "study.lock"),
            "report": report,
        }
    return result


if __name__ == "__main__":
    previous = None
    while True:
        msg = snapshot(Path("run"), previous)
        print(json.dumps(msg, separators=(",", ":"), allow_nan=False), flush=True)
        previous = msg["sample"]
        time.sleep(8)
