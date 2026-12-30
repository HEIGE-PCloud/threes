"""Run a reduced integration test in a separate temporary directory on the host."""

import argparse
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import attention, budget, learn, scale_trial, v1, v1_eval, v1_metrics, v1_stream


def exercise(root, source, initial):
    _, state, _ = v1.restore(root, initial)
    stream = v1_stream.Games(601000000, 16)
    audit = tuple(x[:16] for x in v1_metrics.audit(source))
    fixed = np.array(learn.read(source / "gen-0398/self.bin")[:1024])
    pools = [np.array(learn.read(source / "gen-0396/self.bin")[:4096])]
    progress = {}
    v1.checkpoint(
        root,
        0,
        v1.stage(root),
        state,
        stream,
        {"generation": 0, "started": time.time(), "validation": {"mean_score": 0}},
        progress,
    )
    step = v1_stream.Games.advance
    block = scale_trial.block
    pack = budget.pack
    play = v1_eval.play
    seen = set()
    with (
        patch.object(v1, "GAMES", 8),
        patch.object(v1, "HOLD", 2),
        patch.object(v1, "BATCH", 16),
        patch.object(v1, "UPDATES", 1000),
        patch.object(v1_metrics, "SIZE", 1024),
        patch.object(
            v1_stream.Games, "advance", lambda self, w, g: step(self, w, g, 2, 8)
        ),
        patch.object(
            scale_trial,
            "block",
            lambda *args, **kwargs: block(*args, **kwargs, batch=8),
        ),
        patch.object(budget, "pack", lambda rows, _: pack(rows, 131072)),
        patch.object(
            v1_eval,
            "play",
            lambda model, sims, n, report: play(model, sims, 16, report),
        ),
    ):
        for g in range(1, 6):
            start = time.time()
            out = v1.stage(root)
            data, train, held = v1.collect(
                root, g, stream, attention.mixed(state[3]), out
            )
            ids = np.load(out / "episodes.npy")
            assert ids[:, 6].sum() == 2 and len(ids) == 10
            assert not seen.intersection(ids[:, 0])
            seen.update(ids[:, 0])
            assert (train[:, 31] == 1).sum() == 8 and (held[:, 31] == 1).sum() == 2
            pools.append(train)
            state, curve, probe, count, elapsed = v1.fit(root, g, state, pools, fixed)
            diagnostics, validation = v1.validate(
                root,
                g,
                state,
                probe,
                fixed,
                v1_metrics.sample(held, 1024, g),
                audit,
                out,
            )
            row = {
                "started": start,
                "generation": g,
                "self_play": data,
                "validation": validation,
                "diagnostics": diagnostics,
                "curve": curve,
                "training_seconds": elapsed,
                "replay_rows": count,
            }
            v1.checkpoint(root, g, out, state, stream, row, progress)
            progress, state, stream = v1.restore(root, initial)
            assert progress["latest"] == g and progress["steps"] == 432000 + g * 1000
            with v1_stream.compressed(v1.folder(root, g) / "replay.zst", False) as f:
                np.testing.assert_array_equal(train, v1_stream.get(f))
                np.testing.assert_array_equal(held, v1_stream.get(f))
    print(
        "Verified five temporary cycles including 5,000 updates and five restarts.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("initial", type=Path)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        exercise(Path(d), a.source, a.initial)
