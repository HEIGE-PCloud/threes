"""Build an independent pre-discount V9 rollback directory from Mac backups."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pin(backups, settings, generation, destination, boundary_hash):
    """Copy immutable inputs, including the live lanes, before stream pruning."""
    if destination.exists():
        raise FileExistsError(destination)
    cfg = read(settings)
    old = cfg["commit"]
    if (
        cfg["architecture"] != "swipe-line-v9"
        or "discount_schedule" in cfg
        or cfg["discount"] != 0.995
        or not re.fullmatch("[0-9a-f]{40}", old)
        or generation < max(cfg["window"], cfg["endgame"]["after_generation"])
    ):
        raise ValueError("expected original constant-discount tiered V9 settings")
    base = backups / "swipe-line-v9"
    source = backups / "swipe-line-v1"
    last = base / f"gen-{generation:04d}"
    progress = read(last / "progress.json")
    if (
        read(base / "verified.json")["full"] < generation
        or read(base / "actor.json") != cfg["actor"]
        or progress["latest"] != generation
        or progress["steps"] != cfg["initial_age"] + cfg["steps"] * generation
        or progress["games"] != generation * cfg["games"]
        or "discount_schedule" in read(last / "metrics.json")
        or digest(last / "hashes.json") != boundary_hash
        or digest(base / "gen-0012/hashes.json") != cfg["v8_sha256"]
    ):
        raise ValueError("rollback checkpoint does not match the completed generation")

    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "rollback"
        trainer = staging / base.name
        target = trainer / "run"
        target.mkdir(parents=True)
        staging.chmod(0o700)
        files = {}

        def record(path, expected=None):
            actual = digest(path)
            if expected is not None and actual != expected:
                raise ValueError(f"checksum mismatch: {path}")
            files[str(path.relative_to(staging))] = actual

        def copy(src, dst, expected=None):
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
            record(dst, expected)

        copy(settings, target / "settings.json")
        copy(base / "actor.json", target / "actor.json")
        copy(
            last / "progress.json",
            target / "progress.json",
            read(last / "hashes.json")["progress.json"],
        )
        for i in range(generation + 1):
            name = f"gen-{i:04d}"
            src, dst = base / name, target / name
            copy(src / "hashes.json", dst / "hashes.json")
            hashes = read(dst / "hashes.json")
            needed = {"metrics.json", "progress.json"}
            if i == 13:
                needed.add("prefixes.json")
            if i > generation - cfg["window"]:
                needed.update(["episodes.npy", "replay.zst"])
            if i == generation:
                needed.update(hashes)
                needed.update(["stream.zst", "state.npz", "model.npz"])
            for file in sorted(needed):
                if Path(file).name != file:
                    raise ValueError("invalid checkpoint entry")
                copy(src / file, dst / file, hashes[file])

        source_hash = hashlib.sha256()
        first, final = cfg["initial_groups"]
        for i in range(first, final + 1):
            name = f"gen-{i:04d}"
            src, dst = source / name, staging / source.name / "run" / name
            copy(src / "hashes.json", dst / "hashes.json")
            source_hash.update((dst / "hashes.json").read_bytes())
            hashes = read(dst / "hashes.json")
            for file in ("episodes.npy", "replay.zst"):
                copy(src / file, dst / file, hashes[file])
        if source_hash.hexdigest() != cfg["manifest_sha256"]:
            raise ValueError("source replay manifest mismatch")
        (trainer / "trainer.revision").write_text(old + "\n")
        record(trainer / "trainer.revision")
        archive = trainer / "trainer.tar.gz"
        subprocess.run(
            [
                "git",
                "archive",
                "--format=tar.gz",
                "-o",
                str(archive.resolve()),
                old,
                "scripts/jax_zero",
                "ops",
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )
        record(archive)
        card = staging / "rollback.json"
        card.write_text(
            json.dumps(
                {
                    "architecture": cfg["architecture"],
                    "generation": generation,
                    "original_revision": old,
                    "checkpoint_manifest_sha256": boundary_hash,
                    "replay_groups": [generation - cfg["window"] + 1, generation],
                    "source_groups": [first, final],
                    "progress": progress,
                },
                indent=2,
            )
            + "\n"
        )
        record(card)
        (staging / "SHA256SUMS").write_text(
            "".join(f"{sha}  {name}\n" for name, sha in sorted(files.items()))
        )
        staging.rename(destination)
        print(
            "Pinned",
            destination,
            "files",
            len(files),
            "generation",
            generation,
            "optimizer step",
            progress["steps"],
            "revision",
            old,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backups", type=Path)
    p.add_argument("settings", type=Path, help="Saved original V9 settings.json")
    p.add_argument("generation", type=int)
    p.add_argument("destination", type=Path)
    p.add_argument("boundary_hash", help="SHA-256 of the server checkpoint hashes.json")
    pin(**vars(p.parse_args()))
