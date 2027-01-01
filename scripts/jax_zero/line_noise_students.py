"""Score the exact noise panel using the previous two frozen policy fits."""

import json
from pathlib import Path

import jax
import numpy as np

from . import architecture_trial as trial
from . import line_capacity as cap
from . import line_distill, line_model, line_noise, line_online, v1, v1_metrics

SOURCE = Path("../swipe-capacity-g12/results")
MODELS = {
    "base": "1ab2dbacfe5c7795fd2c711c5622aac827a3462a91cd5966722c77e64e2f9499",
    "8m": "4a00cfba198273a15dfd880a6f6ec16e4b6d4f578d6ea32383ccf4722a89c37a",
}


def run():
    line_noise.guard()
    if jax.default_backend() != "gpu":
        raise RuntimeError("expected CUDA")
    report = v1.read(SOURCE / "report.json")
    rows, ids, turns = line_noise.load()
    template = line_model.initialize(0, **line_online.v8_settings("probe")["model"])
    policies = {}
    for name, digest in MODELS.items():
        path = SOURCE / f"{name}-ema.npz"
        if v1.digest(path) != digest or report["results"][name]["model"] != digest:
            raise ValueError("wrong fitted policy")
        weights = trial.restore(path, cap.expand(template, name))
        policies[name] = line_distill.predict(line_model.mixed(weights), rows)
        kl = v1_metrics.compare(policies[name], rows[:, 26:30])["kl"]
        expected = report["curves"][name][-1]["held"]["kl"]
        np.testing.assert_allclose(kl, expected, atol=1e-7)
        print(name, kl, flush=True)
    path = line_noise.OUT / "students.npz"
    np.savez(path, ids=ids, turns=turns, **policies)
    meta = {"models": MODELS, "sha256": v1.digest(path)}
    v1.save(path.with_suffix(".json"), meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    run()
