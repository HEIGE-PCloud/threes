"""Compare policy error on identical held-out positions, clustering by deal."""

from statistics import NormalDist

import jax
import numpy as np

from . import architecture_trial as trial
from . import line_capacity as cap
from . import line_capacity_trial as study
from . import line_distill as distill
from . import line_distill_data as data
from . import line_model, line_online, v1


def interval(values, ids, z):
    # Keep the per-position mean, but allow arbitrary dependence within games.
    # A long game contributes more observations and only one cluster total.
    mean = float(values.mean())
    _, group = np.unique(ids, return_inverse=True)
    sums = np.bincount(group, weights=values - mean)
    n = len(sums)
    if n < 2:
        raise ValueError("at least two games required")
    se = float(np.sqrt((sums @ sums) * n / (n - 1)) / len(values))
    return [mean, mean - z * se, mean + z * se]


def ablate(weights):
    """Disconnect added channels in a copy, retaining every co-trained base weight."""
    w = jax.tree.map(np.asarray, weights)

    def cut(layer, key, keep=0):
        kernel, bias = layer[key]
        if len(kernel) > keep:
            kernel = kernel.copy()
            kernel[keep:] = 0
            layer[key] = kernel, bias if keep else np.zeros_like(bias)

    line, cell, head, _ = cap.ARMS["base"]
    for b in w["blocks"]:
        cut(b, "write", line)
        cut(b, "down", cell)
        if "attention" in b:
            cut(b["attention"], "out")
    if "lane_policy" in w:
        cut(w["lane_policy"], "out")
    cut(w, "policy", head)
    return jax.device_put(w)


def run():
    if v1.read(study.OUT / "live.json")["phase"] != "Complete":
        raise RuntimeError("expected all fits and games to finish")
    if jax.default_backend() != "gpu" or not study.ready():
        raise RuntimeError("expected an idle GPU host with V8 stopped")
    report = v1.read(study.OUT / "report.json")
    path = study.SOURCE / "held.npz"
    if v1.digest(path) != report["settings"]["panels"]["held"]:
        raise ValueError("changed held-out data")
    with np.load(path, allow_pickle=False) as f:
        rows, ids, turns = f["rows"], f["ids"], f["turns"]
    data.check(rows)
    masks = {
        "all": np.ones(len(rows), bool),
        "before_200": turns < 200,
        "200_to_1199": (turns >= 200) & (turns < 1200),
        "from_1200": turns >= 1200,
    }
    result = {
        "positions": {k: int(m.sum()) for k, m in masks.items()},
        "deals": {k: len(np.unique(ids[m])) for k, m in masks.items()},
        "kl": {},
        "ablation": {},
    }
    template = line_model.initialize(0, **line_online.v8_settings("probe")["model"])
    q = rows[:, 26:30]
    z = NormalDist().inv_cdf(1 - 0.025 / (len(cap.ARMS) - 1))
    base = None
    for name in cap.ARMS:
        path = study.OUT / f"{name}-ema.npz"
        if v1.digest(path) != report["results"][name]["model"]:
            raise ValueError(name)
        weights = trial.restore(path, cap.expand(template, name))
        p = distill.predict(line_model.mixed(weights), rows)
        kl = np.sum(q * np.log(np.maximum(q, 1e-12) / np.maximum(p, 1e-12)), axis=1)
        expected = report["curves"][name][-1]["held"]["kl"]
        np.testing.assert_allclose(kl.mean(), expected, atol=1e-7)
        if name == "base":
            base = kl
        diff = kl.astype(float) - base
        row = {
            k: {
                "mean": float(kl[m].mean()),
                "vs_base": interval(diff[m], ids[m], z),
            }
            for k, m in masks.items()
        }
        result["kl"][name] = row
        if name != "base":
            off = distill.predict(line_model.mixed(ablate(weights)), rows)
            off_kl = np.sum(
                q * np.log(np.maximum(q, 1e-12) / np.maximum(off, 1e-12)), axis=1
            )
            changed = p[:, ::-1].argmax(1) != off[:, ::-1].argmax(1)
            result["ablation"][name] = {
                "changed": int(changed.sum()),
                "total": len(q),
                "mean_tv": float(0.5 * np.abs(off - p).sum(1).mean()),
                "kl_off_minus_on": interval(off_kl.astype(float) - kl, ids, z),
            }
        print(name, row["all"], flush=True)
    v1.save(study.OUT / "held-by-stage.json", result)


if __name__ == "__main__":
    run()
