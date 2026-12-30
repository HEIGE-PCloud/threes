"""Stage a verified Transformer snapshot in a new directory without mutating the backup."""

import argparse
import json
import os
import shutil
from pathlib import Path

from backup import load, sha


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def stage(base, dest):
    info = load(base / "verified.json")
    g = info["full"]
    cfg = load(base / "settings.json")
    if dest.exists():
        raise FileExistsError(dest)
    for line in (base / "source/data.sha256").read_text().splitlines():
        checksum, name = line.split()
        if sha(base / "source" / name) != checksum:
            raise OSError(name)
    run = dest / "transformer-v1" / "run"
    run.mkdir(parents=True)
    shutil.copytree(base / "source", dest / "scale-399", copy_function=link_or_copy)
    for name in ("progress.json", "settings.json"):
        shutil.copyfile(base / name, run / name)
    if load(run / "progress.json")["latest"] != g:
        raise ValueError("invalid snapshot pointer")
    (run.parent / "trainer.revision").write_text(cfg["commit"] + "\n")
    if (base / "scaling").exists():
        shutil.copytree(base / "scaling", run / "scaling")
    for i in range(g + 1):
        name = f"gen-{i:04}"
        source = base / name
        folder = run / name
        folder.mkdir()
        hashes = load(source / "hashes.json")
        shutil.copyfile(source / "hashes.json", folder / "hashes.json")
        for key, expected in hashes.items():
            if key == "stream.zst" and i != g:
                continue
            if key == "replay.zst" and i <= g - 20:
                continue
            if key == "state.npz" and i < g and not (source / key).exists():
                continue
            if Path(key).name != key or sha(source / key) != expected:
                raise OSError(key)
            link_or_copy(source / key, folder / key)
    print(json.dumps({"generation": g, "commit": cfg["commit"], "run": str(run)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("backup", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    stage(args.backup, args.destination)
