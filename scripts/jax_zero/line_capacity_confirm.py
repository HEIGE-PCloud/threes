"""Independent zero-search test of the best observed fixed-budget challenger."""

from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import line_capacity as cap
from . import line_capacity_trial as study
from . import line_distill as distill
from . import line_model, line_online, root_report, v1, v1_eval

CHALLENGERS = ("head", "attention", "lanes", "hybrid")
SEED = 892400000
GAMES = 32768
BATCH = 2048


def select(results):
    return max(CHALLENGERS, key=lambda arm: results[arm]["games"]["mean_score"])


def run():
    if jax.default_backend() != "gpu" or not study.ready():
        raise RuntimeError("requires GPU with V8 stopped")
    if v1.read(study.OUT / "live.json")["phase"] != "Complete":
        raise RuntimeError("unfinished screen")
    path = study.OUT / "report.json"
    screen = v1.read(path)
    candidates = screen["results"]
    winner = select(candidates)
    template = line_model.initialize(0, **line_online.v8_settings("test")["model"])
    results = {}
    arrays = {}
    report = {
        "revision": Path("confirm.revision").read_text().strip(),
        "screen": v1.digest(path),
        "seed": SEED,
        "games": GAMES,
        "simulations": 0,
        "candidates": list(CHALLENGERS),
        "selected": winner,
        "results": results,
    }
    for name in ("base", winner):
        model = study.OUT / f"{name}-ema.npz"
        digest = v1.digest(model)
        if digest != candidates[name]["model"]:
            raise ValueError("model changed after selection")
        w = trial.restore(model, cap.expand(template, name))
        net = line_model.mixed(w)
        parts = []
        for start in range(0, GAMES, BATCH):
            if not study.ready():
                return
            info = {"arm": name, "done": start, "games": GAMES}
            v1.save(study.OUT / "confirm-live.json", info)
            print(info, flush=True)
            parts.append(
                v1_eval.play(net, 0, BATCH, lambda *_: None, seed=SEED + start)
            )
        g = np.concatenate(parts)
        np.testing.assert_array_equal(g[:, 0], SEED + np.arange(GAMES))
        path = study.OUT / f"confirm-{name}.npy"
        np.save(path, g)
        arrays[name] = distill.metrics(g)
        results[name] = v1_eval.summary(g) | {
            "model": digest,
            "sha256": v1.digest(path),
        }
    report["paired"] = root_report.paired(arrays[winner], arrays["base"])
    print(report["paired"], flush=True)
    v1.save(study.OUT / "confirmation.json", report)
    v1.save(study.OUT / "confirm-live.json", {"phase": "Complete", "selected": winner})


if __name__ == "__main__":
    run()
