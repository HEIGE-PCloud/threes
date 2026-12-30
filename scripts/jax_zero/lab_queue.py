"""Run the finite, operator-authored offline queue sequentially on one GPU."""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .lab_feed import activity, read

ROOT = Path("results")
PLAN = Path("experiments/lab-5090/queue.json")


def command(job, args):
    modules = {"fit": ["distill_trial", "fit"], "arch": ["lab_arch"]}
    module, *mode = modules[job["kind"]]
    path = Path(job["file"])
    if (
        path.is_absolute()
        or len(path.parts) != 2
        or ".." in path.parts
        or path.name != "screen.json"
    ):
        raise ValueError(path)
    return [
        sys.executable,
        "-u",
        "-m",
        f"scripts.jax_zero.{module}",
        *mode,
        "data",
        str(ROOT / path.parent),
        *args,
    ]


def status(path, phase, **extra):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(phase=phase, time=time.time(), **extra)))
    tmp.replace(path)


def run():
    # Take one job at a time. Pick up changes to the remaining queue only
    # between jobs, so publishing notes cannot disturb a running process.
    while True:
        jobs = {
            j["id"]: j for j in json.loads((ROOT / "index.json").read_text())["jobs"]
        }
        plan = json.loads(PLAN.read_text())
        for entry in plan:
            job = jobs[entry["id"]]
            cmd = command(job, entry["args"])
            report = ROOT / job["file"]
            record = ROOT / f"job-{job['id']}.json"
            if (
                report.exists()
                and read(report.parent / job["live"]).get("phase") == "Completed"
            ):
                continue
            if report.parent.exists() or read(record).get("phase") in (
                "Failed",
                "Running",
            ):
                print(
                    "Inspect unfinished output before retrying", job["id"], flush=True
                )
                continue
            break
        else:
            print("Queue drained", flush=True)
            return
        if activity():
            time.sleep(10)
            continue
        started = time.time()
        print("Starting", job["id"], *cmd, flush=True)
        status(record, "Running", started=started, pid=os.getpid())
        with record.with_suffix(".log").open("a") as log:
            result = subprocess.run(
                cmd, check=False, stdout=log, stderr=subprocess.STDOUT
            )
        ok = (
            result.returncode == 0
            and bool(read(report))
            and read(report.parent / job["live"]).get("phase") == "Completed"
        )
        status(
            record,
            "Completed" if ok else "Failed",
            started=started,
            code=result.returncode,
        )
        print(job["id"], "completed" if ok else "failed", flush=True)


def main():
    with (ROOT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()


if __name__ == "__main__":
    main()
