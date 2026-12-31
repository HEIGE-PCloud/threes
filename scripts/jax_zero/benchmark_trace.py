"""Export actual game moves for examples/verify_swipe.rs in time-major order."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def write_trace(path, output):
    results = json.loads((path / "report.json").read_text())
    cfg = results["settings"]
    if cfg["exploration_noise"] or cfg["sample_moves"]:
        raise ValueError("validation requires deterministic move selection")
    if (
        hashlib.sha256((path / "games.csv").read_bytes()).hexdigest()
        != results["csv_sha256"]
    ):
        raise ValueError("benchmark CSV checksum failed")
    expected = np.loadtxt(
        path / "games.csv", skiprows=1, delimiter=",", dtype=np.int64, ndmin=2
    )
    ids = np.arange(cfg["games"]) + cfg["seed"]
    np.testing.assert_array_equal(expected[:, 0], ids)
    lengths = np.zeros_like(ids)
    done = np.zeros(len(ids), bool)
    tick = 0
    for file in sorted((path / "chunks").glob("*.npz")):
        if file.stem != f"{tick:06d}":
            raise ValueError(f"unexpected chunk {file}")
        with np.load(file) as f:
            width = f["ids"].shape[0]
            lanes = f["lanes"]
            slots = np.flatnonzero(lanes >= 0)
            ix = lanes[slots]
            np.testing.assert_array_equal(np.sort(ix), np.flatnonzero(~done))
            finished = f["done"][:, slots]
            keep = np.cumsum(finished, axis=0) - finished == 0
            t, j = np.nonzero(keep)
            active = slots[j]
            batch = ix[j]
            rows = f["rows"][t, active]
            visits = rows[:, 26:30] * cfg["simulations"]
            np.testing.assert_allclose(visits, np.rint(visits), rtol=0, atol=1e-4)
            np.testing.assert_array_equal(f["ids"][t, active], ids[batch])
            # Five little-endian u32s followed by 30 f32s, one record per move.
            words = np.empty((len(t), 35), dtype="<u4")
            words[:, 0] = ids[batch]
            words[:, 1] = tick + t + 1
            words[:, 2] = f["points"][t, active]
            words[:, 3] = f["rank"][t, active]
            words[:, 4] = finished[t, j]
            words[:, 5:] = rows.astype("<f4", copy=False).view("<u4")
            output.write(words.tobytes())
            lengths[ix] += keep.sum(0)
            done[ix] = finished.any(0)
        tick += width
    if not done.all():
        raise ValueError("missing terminal moves")
    np.testing.assert_array_equal(lengths, expected[:, 1])
    if lengths.sum() != results["positions"]:
        raise ValueError("wrong move count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    write_trace(parser.parse_args().path, sys.stdout.buffer)
