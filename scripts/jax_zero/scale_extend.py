"""Continue the matched attention fits without resetting Adam or EMA."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from . import architecture_eval
from . import architecture_trial as trial
from . import scale_trial as scale

MODELS = ("hybrid-268k", "transformer-268k")


def resume(folder, name, seed, step):
    meta = json.loads((folder / "trial.json").read_text())
    if (
        meta["updates"],
        meta["seed"],
        meta["batch"],
        meta["ema"],
        meta["params"][name],
    ) != (step, seed, scale.BATCH, scale.EMA, 268126):
        raise ValueError(f"wrong checkpoint config {folder}")
    path = folder / f"{name}-state-{step}.npz"
    state = trial.restore(path, scale.initial(trial.init(name, seed)))
    if int(state[-1]) != step:
        raise ValueError(f"wrong optimizer age in {path}")
    model = trial.load(folder / f"{name}-{step}.npz", name)
    for a, b in zip(jax.tree.leaves(model), jax.tree.leaves(state[3]), strict=True):
        np.testing.assert_array_equal(a, b)
    return state, hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    inputs, held = scale.data(args.source, 399)
    for until in (48000, 96000):
        start = until // 2
        for seed in (401, 402, 403):
            parents = {
                name: (args.hybrid if name == MODELS[0] else args.transformer)
                if start == 24000
                else args.output / str(start)
                for name in MODELS
            }
            parents = {k: v / f"run{seed}" for k, v in parents.items()}
            meta = json.loads((parents[MODELS[0]] / "trial.json").read_text())
            for parent in parents.values():
                cfg = json.loads((parent / "trial.json").read_text())
                if (
                    cfg["train"],
                    cfg["valid"],
                    cfg["train_rows"],
                    cfg["heldout_rows"],
                    cfg["probe_per_split"],
                ) != ([376, 395], [396, 399], len(inputs[0]), held, scale.SAMPLES):
                    raise ValueError("replay mismatch")
            states = {}
            hashes = {}
            for name in MODELS:
                states[name], hashes[name] = resume(parents[name], name, seed, start)
            out = args.output / str(until) / f"run{seed}"
            out.mkdir(exist_ok=False, parents=True)
            meta.update(
                updates=until,
                params={k: 268126 for k in MODELS},
                parent_sha256=hashes,
                start_step=start,
                start_lr=float(scale.rate(start)),
                final_lr=float(scale.rate(until)),
            )
            (out / "trial.json").write_text(json.dumps(meta, indent=2))
            print(
                "restored",
                seed,
                start,
                meta["start_lr"],
                "to",
                until,
                meta["final_lr"],
                flush=True,
            )
            for name in MODELS:
                scale.fit(out, name, seed, inputs, state=states[name], until=until)
            architecture_eval.evaluate(
                argparse.Namespace(
                    source=args.source,
                    run=out,
                    models=MODELS,
                    tasks=["policy", "search"],
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "hybrid", "transformer", "output"):
        parser.add_argument(field, type=Path)
    run(parser.parse_args())
