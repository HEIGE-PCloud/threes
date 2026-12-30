"""Read-only SSH telemetry for one experiment directory. No JAX, no open ports."""

import json
import os
import sys
import time
from pathlib import Path

from .lab_analysis import overview, summarize
from .lab_host import Sampler


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def activity():
    # Match only this lab's python modules. Do not stream process arguments.
    running = set()
    for file in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if (file.parent / "cwd").resolve() != Path.cwd():
                continue
            argv = file.read_bytes().decode().split("\0")
            if "scripts.jax_zero.efficiency" in argv:
                running.add(argv[argv.index("scripts.jax_zero.efficiency") + 2])
            if "scripts.jax_zero.lab_arch" in argv:
                running.add("arch:" + argv[argv.index("scripts.jax_zero.lab_arch") + 2])
            if "scripts.jax_zero.distill_trial" in argv:
                i = argv.index("scripts.jax_zero.distill_trial")
                running.add(
                    argv[i + 1]
                    + ":"
                    + argv[i + 2 if argv[i + 1] == "confirm" else i + 3]
                )
        except (OSError, ValueError, IndexError, RuntimeError):
            continue
    return running


def snapshot(root, running, now):
    jobs = []
    for item in read(root / "index.json").get("jobs", []):
        # Only include explicit, aggregate reports listed by the operator.
        entry = dict(item)
        path = root / item["file"]
        report = read(path)
        # Supplemental comparisons use saved games, so the trainer can keep
        # writing its own report while we add a paired timing comparison.
        if item.get("timing") and report:
            for name, pair in read(path.parent / item["timing"]).items():
                row = report["results"].get(name)
                if row and "vs_time" not in row:
                    row.update(pair)
        live = read(path.parent / item["live"]) if "live" in item else {}
        active = item.get("process", str(path)) in running
        record = read(root / f"job-{item.get('id')}.json")
        finished = bool(report) and (not live or live.get("phase") == "Completed")
        if finished:
            state = "complete"
            if item.get("study") == "outcome-full" and not entry.get("conclusion"):
                # Keep the original win-rate analysis in the saved report.
                rows = report["results"]
                mean = rows["milestone"]["mean_score"]
                ref = rows["score"]["mean_score"]
                delta, lo, hi = rows["milestone"]["vs_control"]
                entry["conclusion"] = (
                    f"Milestone search averaged {mean:,.0f} versus {ref:,.0f} for quarter. "
                    f"Paired difference {delta:+,.0f} points (95% interval {lo:+,.0f} to {hi:+,.0f})."
                )
                entry["note"] = report.get("conclusion", "")
            elif report.get("conclusion") and not entry.get("conclusion"):
                entry["conclusion"] = report["conclusion"]
                if report.get("note"):
                    entry["note"] = report["note"]
            elif "conclusion" not in entry:
                entry.update(summarize(item.get("kind"), report))
        elif active:
            state = "running"
        elif record.get("phase") == "Failed":
            state = "failed"
        elif live or record.get("phase") == "Running":
            state = "interrupted"
        elif item.get("after") and not (root / item["after"]).is_file():
            state = "queued"
        else:
            state = item.get("waiting", "pending")
        if report:
            entry.update(report=report, modified=path.stat().st_mtime)
        entry.update(state=state, progress=live or record)
        jobs.append(entry)
    return {"jobs": jobs, "now": now, "findings": overview(jobs)}


def main():
    root = Path(sys.argv[1])
    sampler = Sampler(root)
    while True:
        try:
            data = snapshot(root, activity(), time.time())
            data["sample"] = sampler.sample()
            print(json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)
        except (OSError, ValueError) as exc:
            if isinstance(exc, BrokenPipeError):
                os._exit(0)
            print(type(exc).__name__, file=sys.stderr, flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
