"""Freeze and check one completed v1 replay window for swipe-line initialization.

Prepare on the backup host. Verify and load on the training host. No JAX import,
optimizer state, actor snapshots, model checkpoints or gameplay validation files.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FILES = ("episodes.npy", "replay.zst")
SCHEMA = "threes-v1-replay-1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, info):
    path.write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n")


def describe(ep, gen, seen, games, held):
    if (
        ep.shape != (games + held, 7)
        or ep.dtype != np.int64
        or np.any(ep[:, 1] <= 0)
        or np.any(ep[:, 4] < 0)
        or np.any(ep[:, 4] > ep[:, 5])
        or np.any(ep[:, 5] >= gen)
    ):
        raise ValueError(f"bad episode metadata at generation {gen}")
    ids = set(ep[:, 0].tolist())
    if len(ids) != len(ep) or seen.intersection(ids):
        raise ValueError("duplicate deal in replay")
    seen.update(ids)
    info = {}
    for group, kind, expected in ((0, "train", games), (1, "held", held)):
        part = ep[ep[:, 6] == group]
        if len(part) != expected:
            raise ValueError("incorrect game split")
        info[kind] = {
            "games": len(part),
            "positions": int(part[:, 1].sum()),
            "reached_6144": int((part[:, 3] >= 14).sum()),
            "wins": int((part[:, 3] == 15).sum()),
        }
    return info


def summarize(entries):
    return {
        kind: {k: sum(e[kind][k] for e in entries) for k in entries[0][kind]}
        for kind in ("train", "held")
    }


def prepare(source, destination):
    settings = read(source / "settings.json")
    progress = read(source / "progress.json")
    last = progress["latest"]
    window = settings["window"]
    first = last - window + 1
    if (
        first < 1
        or (
            settings["architecture"],
            window,
            settings["games"],
            settings["extra"],
            settings["simulations"],
            settings["discount"],
        )
        != ("transformer-268k", 20, 2048, 21, 256, 0.995)
        or progress != read(source / f"gen-{last:04d}" / "progress.json")
    ):
        raise ValueError("expected a complete Transformer v1 replay window")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    entries = []
    with tempfile.TemporaryDirectory(dir=destination.parent) as d:
        root = Path(d)
        for g in range(first, last + 1):
            name = f"gen-{g:04d}"
            src = source / name
            dst = root / name
            dst.mkdir()
            checks = read(src / "hashes.json")
            selected = {f: checks[f] for f in FILES}
            for f in FILES:
                shutil.copyfile(src / f, dst / f)
                if digest(dst / f) != selected[f]:
                    raise ValueError(f"source checksum mismatch at {name}/{f}")
            save(dst / "hashes.json", selected)
            ep = np.load(dst / "episodes.npy", allow_pickle=False)
            info = describe(ep, g, seen, settings["games"], settings["extra"])
            if digest(src / "metrics.json") != checks["metrics.json"]:
                raise ValueError("metrics checksum mismatch")
            m = read(src / "metrics.json")
            if (
                m["generation"] != g
                or any(
                    m["self_play"][k] != v
                    for k, v in info["train"].items()
                    if k != "reached_6144"
                )
                or m["self_play"]["reached"][2] != info["train"]["reached_6144"]
            ):
                raise ValueError(f"training totals disagree at {name}")
            entries.append({"generation": g, "files": selected, **info})
        manifest = {
            "schema": SCHEMA,
            "first": first,
            "last": last,
            "entries": entries,
            "teacher": {
                k: settings[k]
                for k in (
                    "commit",
                    "architecture",
                    "discount",
                    "simulations",
                    "batch",
                    "games",
                    "extra",
                    "window",
                )
            },
            "totals": summarize(entries),
        }
        save(root / "manifest.json", manifest)
        root.rename(destination)
    return manifest


def check_rows(rows, ep):
    lengths = ep[:, 1]
    if rows.dtype != np.float32 or rows.shape != (lengths.sum(), 34):
        raise ValueError("unexpected replay array")
    if not np.array_equal(
        rows[:, 31], np.repeat(lengths.cumsum(), lengths) - np.arange(len(rows))
    ):
        raise ValueError("episode boundaries")
    for field, column in ((30, 3), (32, 2)):
        if not np.array_equal(rows[:, field], np.repeat(ep[:, column], lengths)):
            raise ValueError("incorrect outcome label")
    for start in range(0, len(rows), 65536):
        block = rows[start : start + 65536]
        cards = block[:, :17]
        policy = block[:, 26:30]
        if (
            not np.isfinite(block).all()
            or np.any(cards < 0)
            or np.any(cards > 15)
            or not np.array_equal(cards, cards.astype("u1"))
        ):
            raise ValueError("invalid board or nonfinite replay")
        # Visit fractions such as 353/384 round in float32. Accumulate in
        # float64 so the tolerance covers only storage and division rounding.
        mass = policy.sum(axis=1, dtype=np.float64)
        if (
            np.any(policy < 0)
            or np.any(policy > 1)
            or np.any(np.abs(mass - 1) > np.finfo(np.float32).eps)
            or np.any((block[:, 22:26] < 0) & (policy > 0))
        ):
            raise ValueError("invalid search policy")


def load(root, *, pack=True):
    """Check every split and optionally return (boards, features), edges, held.

    Edges are half-open training offsets keyed by generation. The second array
    in each v1 file holds entire disjoint games, excluded from both training arrays.
    """
    m = read(root / "manifest.json")
    first, last = m["first"], m["last"]
    if (
        m["schema"] != SCHEMA
        or last - first != 19
        or [e["generation"] for e in m["entries"]] != list(range(first, last + 1))
        or m["totals"] != summarize(m["entries"])
    ):
        raise ValueError("incomplete replay manifest")
    n = m["totals"]["train"]["positions"]
    if pack:
        boards = np.empty((n, 16), dtype="u1")
        other = np.empty((n, 18), dtype="f")
    edges = {first: 0}
    seen = set()
    held = []
    for entry in m["entries"]:
        gen = entry["generation"]
        folder = root / f"gen-{gen:04d}"
        checks = entry["files"]
        if read(folder / "hashes.json") != checks or any(
            digest(folder / f) != checks[f] for f in FILES
        ):
            raise ValueError(f"checksum mismatch at {gen}")
        ep = np.load(folder / "episodes.npy", allow_pickle=False)
        info = describe(ep, gen, seen, 2048, 21)
        if any(entry[k] != v for k, v in info.items()):
            raise ValueError("split totals mismatch")
        edges[gen + 1] = edges[gen] + info["train"]["positions"]
        with subprocess.Popen(
            ["zstd", "-qdc", str(folder / "replay.zst")], stdout=subprocess.PIPE
        ) as proc:
            with proc.stdout as stream:
                for group in (0, 1):
                    rows = np.lib.format.read_array(
                        SimpleNamespace(read=stream.read), allow_pickle=False
                    )
                    check_rows(rows, ep[ep[:, 6] == group])
                    if pack and group == 0:
                        ix = slice(edges[gen], edges[gen + 1])
                        boards[ix], other[ix] = rows[:, :16], rows[:, 16:]
                    elif pack:
                        held.append(rows)
                    del rows
                if stream.read(1):
                    raise ValueError("extra data in replay")
            if proc.wait():
                raise ValueError("zstd replay decode failed")
    if pack:
        return (boards, other), edges, np.concatenate(held)
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("destination", type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("destination", type=Path)
    a = p.parse_args()
    m = (
        prepare(a.source, a.destination)
        if a.mode == "prepare"
        else load(a.destination, pack=False)
    )
    print(json.dumps({k: m[k] for k in ("first", "last", "totals")}, indent=2))
    print("Manifest SHA-256", digest(a.destination / "manifest.json"))
