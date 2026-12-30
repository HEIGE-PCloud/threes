"""Cover all large four-swipe errors beyond the first and peak warnings."""

from pathlib import Path

import branches
import jax
import numpy as np

if __name__ == "__main__":
    assert jax.default_backend() == "gpu"
    p = branches.load()
    r = p["risk4"]
    best = np.where(r < 0, 2, r).min(1)
    danger = np.flatnonzero((r[np.arange(len(r)), p["action"]] - best) >= 0.10 - 1e-8)
    peak, first = branches.candidates(p, np.load("screen.npz")["survival"])
    original = np.unique(np.r_[peak, first])
    extra = np.setdiff1d(danger, original)
    print("additional cases", len(extra), flush=True)
    w, _ = branches.network.load(Path("model.npz"))
    case, direction = np.nonzero(p["rows"][extra, 22:26] == 0)
    draws = branches.DRAWS
    index = np.repeat(extra[case], draws)
    ids = (
        200000000 + (len(original) + case[:, None]) * draws + np.arange(draws)
    ).reshape(-1)
    branches.WIDTH = 2048
    branches.test(w, p, index, np.repeat(direction, draws), ids, "extra.npz")
