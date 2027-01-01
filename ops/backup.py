"""Incremental, verified Mac copies, pulled over the existing SSH connection."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def publish(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


SYNC = "swipe-line-v3"
V4 = "swipe-line-v4"
V5 = "swipe-line-v5"
V6 = "swipe-line-v6"
V7 = "swipe-line-v7"
V8 = "swipe-line-v8"
V9 = "swipe-line-v9"
SWIPE_AGES = {
    "swipe-line-v1": 96000,
    "swipe-line-v2": 384000,
    SYNC: 384000,
    V4: 384000,
    V5: 384000,
    V6: 384000,
    V7: 384000,
    V8: 384000,
    V9: 384000,
}


def replay_start(settings, full):
    window = max(1, settings.get("window", 20))
    first = max(0, full - window + 1)
    if settings.get("architecture") == V5:
        # Two V4 files supply one 4,096-game group during the transition.
        first -= max(0, window - (full - settings["group_switch_after"]))
    return first


def expected_steps(settings, generation):
    arch = settings.get("architecture")
    initial = SWIPE_AGES.get(arch, 432000)
    if arch in (V6, V7, V8, V9):
        schedule = (2048, 21, 20) if arch != V6 else (4096, 42, 4)
        gain = arch in (V8, V9)
        actor = settings["actor"]
        if arch == V9 and (
            settings["scaled_after"] != 12
            or generation < 12
            or actor.get("search") != {"tree": "root-scaled", "simulations": 256}
        ):
            raise ValueError("invalid V9 search transition")
        if (
            settings["steps"] != 12000
            or (settings["games"], settings["extra"], settings["window"]) != schedule
            or actor.get("scale") != ("board_score_plus_floor" if gain else 1594323)
            or settings["discount"] != (0.995 if gain else 1.0)
            or settings["score_loss"] != "mse"
            or (
                gain
                and (
                    actor.get("value") != "discounted_gain"
                    or actor.get("floor") != 25000
                    or actor.get("discount") != 0.995
                    or not settings["model"].get("discounted_gain")
                )
            )
        ):
            raise ValueError(f"invalid {arch} configuration")
        if arch in (V7, V8, V9) and (
            settings["parameters"] != 1025570
            or settings["model"]["policy_hidden"] != 64
            or settings["model"]["value_hidden"] != 128
            or not settings["model"]["scalar_score"]
        ):
            raise ValueError(f"invalid {arch} model")
        return initial + generation * settings["steps"]
    if arch == V5 and (
        settings["group_switch_after"] != 31
        or generation < 31
        or settings["games"] != 4096
        or settings["extra"] != 42
        or settings["window"] != 4
    ):
        raise ValueError("invalid V5 schedule")
    if arch in (V4, V5):
        if (
            generation < 20
            or settings["switch_after"] != 20
            or settings["steps"] != 12000
        ):
            raise ValueError("invalid optimizer schedule")
        return initial + 20 * 48000 + (generation - 20) * 12000
    return initial + generation * 48000


def verify_source(source, settings, first):
    if settings["architecture"] == SYNC:
        # Gen 0 is self-contained, including the fixed diagnostic sample.
        return (
            settings["window"] == 0
            and settings["epochs"] == 2
            and settings["games"] == 4096
        )
    if settings["architecture"] == "swipe-line-v1":
        return sha(source / "manifest.json") == settings["manifest_sha256"]
    digest = hashlib.sha256()
    for i in range(134, 164):
        folder = source / f"gen-{i:04}"
        digest.update((folder / "hashes.json").read_bytes())
        if first:
            checks = load(folder / "hashes.json")
            for name in ("episodes.npy", "replay.zst"):
                if sha(folder / name) != checks[name]:
                    raise OSError(f"corrupt bootstrap {i} {name}")
    return digest.hexdigest() == settings["manifest_sha256"]


def send(last, previous, force):
    root = Path("run")
    if not (root / "progress.json").exists():
        return
    latest = load(root / "progress.json")["latest"]
    architecture = load(root / "settings.json").get("architecture")
    swipe = architecture in SWIPE_AGES
    live = load(root / "live.json", {})
    stopped = live.get("phase") == "Stopped" or load(root / "failure.json", {}).get(
        "time", 0
    ) > live.get("time", 0)
    full = latest if swipe or force or stopped else max(previous, latest // 25 * 25)
    if latest == last and full == previous and not force:
        return
    if latest > 5 and latest // 10 <= last // 10 and full <= previous and not force:
        return
    if full < previous or latest < last:
        raise RuntimeError("remote run moved backwards")

    def line(x):
        sys.stdout.buffer.write(json.dumps(x).encode() + b"\n")

    def transfer(path, name, checksum=None):
        with path.open("rb") as src:
            line([name, os.fstat(src.fileno()).st_size, checksum or sha(path)])
            shutil.copyfileobj(src, sys.stdout.buffer, 2**20)

    line([latest, full])
    # A scheduling-only trainer upgrade can change the restore revision.
    transfer(root / "settings.json", "settings.json")
    if swipe:
        transfer(root / "actor.json", "actor.json")
    elif last < 0:
        base = Path("../scale-399")
        for name in [
            "data.sha256",
            "data/positions.npz",
            "data/risk.csv",
            "data/settings.json",
        ]:
            transfer(base / name, "source/" + name)
    for i in range(last + 1, latest + 1):
        sub = root / f"gen-{i:04}"
        hashes = load(sub / "hashes.json")
        transfer(sub / "hashes.json", f"{sub.name}/hashes.json")
        for key, value in hashes.items():
            if key == "stream.zst" or (key == "replay.zst" and not swipe):
                continue
            if key == "state.npz" and not (sub / key).exists() and i < full:
                continue
            transfer(sub / key, f"{sub.name}/{key}", value)
    if full > previous and architecture != SYNC:
        for i in [] if swipe else range(max(1, full - 19), full + 1):
            sub = root / f"gen-{i:04}"
            transfer(
                sub / "replay.zst",
                f"{sub.name}/replay.zst",
                load(sub / "hashes.json")["replay.zst"],
            )
        sub = root / f"gen-{full:04}"
        transfer(
            sub / "stream.zst",
            f"{sub.name}/stream.zst",
            load(sub / "hashes.json")["stream.zst"],
        )
    for path in sorted((root / "scaling").glob("*/search-*.json")):
        for p in (path, path.with_suffix(".csv")):
            transfer(p, str(p.relative_to(root)))
    line(None)


def receive(f, directory):
    header = f.readline()
    if not header:
        return None
    latest, full = json.loads(header)
    while True:
        spec = json.loads(f.readline())
        if spec is None:
            break
        name, n, expected = spec
        if (
            not re.fullmatch(
                r"(?:source/(?:data/)?[\w.]+|settings\.json|actor\.json|gen-\d+/[\w.]+|scaling/\d+/search-\d+\.(?:csv|json))",
                name,
            )
            or ".." in name
            or n < 0
        ):
            raise ValueError(name)
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as out:
            while n:
                chunk = f.read(min(n, 2**20))
                if not chunk:
                    raise EOFError(name)
                out.write(chunk)
                h.update(chunk)
                n -= len(chunk)
        if h.hexdigest() != expected:
            raise OSError("checksum failure " + name)
        tmp.replace(path)
    return latest, full


def source_files(base, cnn):
    for line in (base / "source/data.sha256").read_text().splitlines():
        expected, rel = line.split()
        if not re.fullmatch(r"data/(?:gen-\d+/)?[\w.]+", rel) or ".." in rel:
            raise ValueError(rel)
        dst = base / "source" / rel
        if not dst.exists():
            original = cnn / Path(rel).relative_to("data")
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(original, dst)
        if sha(dst) != expected:
            raise OSError(rel)


def check_sync_progress(base, settings, full, progress):
    zero = base / "gen-0000"
    if sha(zero / "fixed.npy") != load(zero / "hashes.json")["fixed.npy"]:
        raise ValueError("bad fixed probe")
    steps = settings["initial_age"]
    positions = 0
    batch = settings["train_batch"]
    for i in range(1, full + 1):
        row = load(base / f"gen-{i:04}/metrics.json")
        games = row["self_play"]
        count = games["positions"]
        expected = settings["epochs"] * ((count + batch - 1) // batch)
        if (
            count <= 0
            or row["updates"] != expected
            or row["epochs"] != settings["epochs"]
            or games["games"] != settings["games"]
            or games["first_version"] != i - 1
            or games["last_version"] != i - 1
        ):
            raise ValueError("bad frozen cohort")
        steps += expected
        positions += count
    if (
        progress["games"] != full * settings["games"]
        or progress["positions"] != positions
        or progress["steps"] != steps
        or progress["latest"] != full
    ):
        raise ValueError("optimizer age or cohort mismatch")


def pull(args):
    base = args.directory.resolve()
    before = load(base / "verified.json", {"generation": -1, "full": -1})
    last, previous = before["generation"], before["full"]
    ssh = [
        "/usr/bin/ssh",
        "-T",
        "-oBatchMode=yes",
        "-oIdentitiesOnly=yes",
        "-oStrictHostKeyChecking=yes",
        "-oForwardAgent=no",
        "-oConnectTimeout=15",
        "-oServerAliveInterval=20",
        "-oServerAliveCountMax=3",
        "-i",
        str(args.identity),
        "-p",
        str(args.port),
        args.host,
    ]
    remote = "cd " + shlex.quote(args.remote) + " && "
    cmd = f"python3 -Bu ops/backup.py send {last} {previous}" + (
        " --force" if args.force else ""
    )
    with subprocess.Popen(ssh + [remote + cmd], stdout=subprocess.PIPE) as p:
        got = receive(p.stdout, base)
    if p.returncode:
        raise OSError("transfer failed")
    if got:
        generation, full = got
        settings = load(base / "settings.json")
        swipe = settings.get("architecture") in SWIPE_AGES
        if swipe:
            if (
                not verify_source(args.cnn, settings, previous < 0)
                or settings["actor"] != load(base / "actor.json")
                or settings["initial_age"] != SWIPE_AGES[settings["architecture"]]
                or full != generation
            ):
                raise ValueError("Swipe-Line recovery prerequisites")
        elif previous < 0:
            source_files(base, args.cnn)
        if full != previous or args.force:
            for i in range(replay_start(settings, full), full + 1):
                sub = base / f"gen-{i:04}"
                hashes = load(sub / "hashes.json")
                for name, expected in hashes.items():
                    if i != full and name != "replay.zst":
                        continue
                    if sha(sub / name) != expected:
                        raise OSError(name)
            progress = load(base / f"gen-{full:04}" / "progress.json")
            if settings.get("architecture") == SYNC:
                check_sync_progress(base, settings, full, progress)
            elif progress["latest"] != full or progress["steps"] != expected_steps(
                settings, full
            ):
                raise ValueError("optimizer age")
            if settings.get("architecture") in (V4, V5) and (
                sha(base / "gen-0020/hashes.json") != settings["parent_sha256"]
            ):
                raise ValueError("incorrect V2 parent")
            if settings.get("architecture") == V5 and (
                sha(base / "gen-0031/hashes.json") != settings["v4_sha256"]
                or progress["games"] != 31 * 2048 + (full - 31) * 4096
            ):
                raise ValueError("incorrect V4 parent or V5 game count")
            if settings.get("architecture") in (V6, V7, V8, V9) and (
                progress["games"] != full * settings["games"]
            ):
                raise ValueError("incorrect scalar run game count")
            if settings.get("architecture") == V9:
                if sha(base / "gen-0012/hashes.json") != settings["v8_sha256"]:
                    raise ValueError("incorrect V8 parent")
                if full > 12:
                    first = base / "gen-0013"
                    if (
                        sha(first / "prefixes.json")
                        != load(first / "hashes.json")["prefixes.json"]
                    ):
                        raise ValueError("incorrect V9 search boundary")
            publish(base / "progress.json", progress)
        status = {"generation": generation, "full": full, "time": time.time()}
        publish(base / "verified.json", status)
        print("verified", status, flush=True)
        # Only age out bulk replay and actor data from superseded snapshots.
        if full > previous > 0:
            for i in range(max(1, previous - 19), previous + 1):
                sub = base / f"gen-{i:04}"
                if not swipe and i < full - 19:
                    (sub / "replay.zst").unlink(missing_ok=True)
                if not swipe or i % 25:
                    (sub / "stream.zst").unlink(missing_ok=True)
    status = load(base / "verified.json")
    if status and (got or load(base / "last-announced.json") != status):
        data = shlex.quote(json.dumps(status))
        subprocess.run(
            ssh
            + [
                remote
                + "printf '%s' "
                + data
                + " >run/backup.part && mv run/backup.part run/backup.json"
            ],
            check=True,
        )
        publish(base / "last-announced.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    command = parser.add_subparsers(dest="command", required=True)
    s = command.add_parser("send")
    s.add_argument("last", type=int)
    s.add_argument("previous", type=int)
    s.add_argument("--force", action="store_true")
    a = command.add_parser("pull")
    a.add_argument("directory", type=Path)
    a.add_argument("--host", required=True)
    a.add_argument("--port", type=int, required=True)
    a.add_argument("--remote", required=True)
    a.add_argument("--identity", type=Path, required=True)
    a.add_argument("--cnn", "--source", type=Path, required=True)
    a.add_argument("--force", action="store_true")
    options = parser.parse_args()
    if options.command == "send":
        send(options.last, options.previous, options.force)
    else:
        os.umask(0o077)
        options.directory.mkdir(parents=True, exist_ok=True)
        with (options.directory / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pull(options)
