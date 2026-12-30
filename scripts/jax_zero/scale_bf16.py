"""Separate the effects of mixed-precision training and inference."""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from . import architecture_eval as ev
from . import architecture_trial as trial
from . import attention
from . import scale_extend as ext
from . import scale_trial as scale


def train(a):
    inputs, held = scale.data(a.source, 399)
    for seed in (401, 402, 403):
        run = f"run{seed}"
        reference = a.reference / "48000" / run
        meta = json.loads((reference / "trial.json").read_text())
        if meta["train_rows"] != len(inputs[0]) or meta["heldout_rows"] != held:
            raise ValueError("unexpected replay")
        out = a.output / run
        if a.resume and (out / "trial.json").exists():
            existing = json.loads((out / "trial.json").read_text())
            if (
                existing.get("compute") == "bf16"
                and existing["seed"] == seed
                and existing["parent_sha256"] == meta["parent_sha256"]
                and all(
                    (out / f"{k}-{suffix}").is_file()
                    for k in a.models
                    for suffix in (
                        "48000.npz",
                        "state-48000.npz",
                        "search.json",
                        "eval.json",
                        "games.csv",
                    )
                )
            ):
                print("keeping completed fit", seed, flush=True)
                continue
        out.mkdir(parents=True, exist_ok=False)
        meta["params"] = {k: meta["params"][k] for k in a.models}
        (out / "trial.json").write_text(
            json.dumps({**meta, "compute": "bf16", "evaluate": "fp32"}, indent=2)
        )
        for name, parent in zip(ext.MODELS, (a.hybrid, a.transformer), strict=True):
            if name not in a.models:
                continue
            state, sha = ext.resume(parent / run, name, seed, 24000)
            if sha != meta["parent_sha256"][name]:
                raise ValueError("parent mismatch")
            scale.fit(out, name, seed, inputs, state=state, until=48000, bf16=True)
        ev.evaluate(
            argparse.Namespace(
                source=a.source, run=out, models=a.models, tasks=["policy", "search"]
            )
        )


def compare(w, p, excess, measure):
    models = {"fp32": w, "bf16": attention.mixed(w)}
    result = {}
    if measure:
        result["inference"] = ev.throughput(models, p)
    # Same tactical data and random keys for both precisions. Include ordinary
    # positions to fill one realistic batch, timing the complete PUCT decision.
    risk = excess.max(1) >= 0.1 - 1e-8
    ix = np.concatenate([np.flatnonzero(risk), np.flatnonzero(~risk)])[:8192]
    x, t, ids = jax.device_put((p["rows"][ix, :26], p["turn"][ix], p["ids"][ix]))
    outputs = {}
    search_actions = {}
    for k, m in models.items():
        policy, value = jax.device_get(ev.predict(m, x))
        if not (np.isfinite(policy).all() and np.isfinite(value).all()):
            raise FloatingPointError("inference")
        outputs[k] = (policy, value)
        search_actions[k] = np.asarray(ev.solve(m, x, t, ids))
        if not (p["rows"][ix, 22 + search_actions[k]] == 0).all():
            raise ValueError("illegal action")
    if measure:
        rates = {k: [] for k in models}
        for i in range(4):
            for k in list(models) if i % 2 == 0 else list(models)[::-1]:
                start = time.perf_counter()
                acts = ev.solve(models[k], x, t, ids)
                jax.block_until_ready(acts)
                rates[k].append(len(ix) / (time.perf_counter() - start))
        result["search_decisions_per_second"] = rates
    (pa, va), (pb, vb) = outputs.values()
    result.update(
        positions=len(ix),
        policy_agreement=float(np.mean(pa.argmax(1) == pb.argmax(1))),
        mean_policy_tv=float(np.abs(pa - pb).sum(1).mean() / 2),
        mean_abs_value_error=float(np.mean(np.abs(va - vb))),
        search_agreement=float(
            np.mean(search_actions["fp32"] == search_actions["bf16"])
        ),
        risky={
            k: int((excess[ix, a] >= 0.1 - 1e-8).sum())
            for k, a in search_actions.items()
        },
    )
    return result


def inference(a):
    p, excess = ev.audit_data(a.source)
    for name in a.models:
        for seed in (401, 402, 403):
            run = f"run{seed}"
            w = trial.load(a.reference / "96000" / run / f"{name}-96000.npz", name)
            result = compare(w, p, excess, seed == 401)
            result["policy_play"] = {}
            for key, model in (("fp32", w), ("bf16", attention.mixed(w))):
                games = ev.play(model)
                result["policy_play"][key] = ev.table(games[512:])
            print(
                name,
                seed,
                result["policy_agreement"],
                result["search_agreement"],
                result["risky"],
                flush=True,
            )
            (a.output / run / f"{name}-precision.json").write_text(
                json.dumps(result, indent=2)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "hybrid", "transformer", "reference", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--models", nargs="+", choices=ext.MODELS, default=ext.MODELS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    train(args)
    inference(args)
