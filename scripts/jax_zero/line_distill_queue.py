"""Wait outside JAX until both frozen search jobs have published their reports."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("../swipe-line-v8/run")
SEARCH = Path("../swipe-search-g12/results")
CONTROL = SEARCH / "v8-g12-s256"
OUT = Path("results")
JOBS = ("threes-search-controls", "threes-search-methods")
EXPECTED = {
    "v7-g12-s0",
    "v7-g12-s256",
    "v8-g12-s0",
    "v8-g12-s256",
    "v8-g12-s256-scaled",
    "v8-g12-s256-halving",
    "v8-g12-s256-stratified",
}


def ready(states, complete):
    if set(states) != set(JOBS):
        raise RuntimeError(f"Missing search job: {states}")
    if any(state in ("RUNNING", "STARTING", "STOPPING") for state in states.values()):
        return False
    if any(state != "EXITED" for state in states.values()) or not EXPECTED <= complete:
        raise RuntimeError(
            f"Incomplete search jobs: {states}, missing {sorted(EXPECTED - complete)}"
        )
    return True


def preflight(revision):
    # On deployment use the CPU backend to exercise the real archive reader.
    import numpy as np

    from . import line_distill as study
    from . import line_distill_data as data

    data.verify_teacher(ROOT)
    held, _, _ = data.sample(
        data.archived(CONTROL),
        data.HELD,
        np.random.default_rng(study.FIT_SEED),
        data.EVAL_SEED,
        data.GAMES,
    )
    data.check(held)
    print(json.dumps(study.settings(revision)), flush=True)


def wait(revision):
    OUT.mkdir(exist_ok=True)
    while True:
        if (OUT / "STOP").exists():
            return
        if (
            not (ROOT / "STOP").is_file()
            or json.loads((ROOT / "live.json").read_text())["phase"] != "Stopped"
        ):
            raise RuntimeError("V8 trainer must remain paused")
        result = subprocess.run(
            ["supervisorctl", "status", *JOBS],
            capture_output=True,
            text=True,
            check=False,
        )
        states = {
            words[0]: words[1]
            for line in result.stdout.splitlines()
            if len(words := line.split()) >= 2 and words[0] in JOBS
        }
        complete = {path.parent.name for path in SEARCH.glob("v*-g12-s*/report.json")}
        if ready(states, complete):
            break
        status = {
            "phase": "Waiting for search",
            "revision": revision,
            "time": time.time(),
            "workers": states,
            "pending": sorted(EXPECTED - complete),
        }
        tmp = OUT / "live.tmp"
        tmp.write_text(json.dumps(status, indent=2))
        tmp.replace(OUT / "live.json")
        print(status, flush=True)
        time.sleep(30)
    from . import root_report

    summary = root_report.summarize(SEARCH)
    if not EXPECTED <= summary["means"].keys():
        raise ValueError("incomplete paired comparison")
    print("Search complete. Starting five-student study.", flush=True)
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-Bu",
            "-m",
            "scripts.jax_zero.line_distill",
            str(ROOT),
            str(CONTROL),
            str(OUT),
            "--revision",
            revision,
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    revision = Path("study.revision").read_text().strip()
    if args.check:
        preflight(revision)
    else:
        wait(revision)
