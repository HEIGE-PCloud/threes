"""Supervise one continuous run through checkpoints and an optional successor."""

import argparse
import fcntl
import json
import math
import shutil
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

import numpy as np

from . import __main__ as cli
from . import actor, budget, learn, network

SPAN = 12
BLOCK = 3 * SPAN


def read(path):
    return json.loads(path.read_text())


def summary(rows):
    v = [m["validation"] for m in rows]
    s = [m["self_play"] for m in rows]
    result = {
        "validation": mean(x["mean_score"] for x in v),
        "validation_median": mean(x["median_score"] for x in v),
        "validation_moves": mean(x["mean_moves"] for x in v),
        "score": mean(x["mean_score"] for x in s),
        "median": mean(x["median_score"] for x in s),
        "moves": mean(x["mean_moves"] for x in s),
        "wins": sum(x["wins"] for x in s),
    }
    for i, tile in enumerate((1536, 3072, 6144)):
        result[str(tile)] = (
            100 * sum(x["reached"][i] for x in s) / sum(x["games"] for x in s)
        )
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("nonfinite metrics")
    return result


def trend(rows):
    """Require broad stagnation. Even small sustained primary gains count."""
    if len(rows) != BLOCK:
        raise ValueError("missing history")
    first, mid, last = windows = [
        summary(rows[i : i + SPAN]) for i in range(0, BLOCK, SPAN)
    ]
    signals = []
    if (
        last["validation"] > mid["validation"]
        or last["validation"] > first["validation"]
    ):
        signals.append("validation")
    for name in ("validation_median", "validation_moves", "score", "median", "moves"):
        if last[name] > 1.015 * mean([first[name], mid[name]]):
            signals.append(name)
    for key, delta in (("1536", 1), ("3072", 1), ("6144", 0.5), ("wins", 1)):
        if last[key] > mean([first[key], mid[key]]) + delta:
            signals.append(key)
    return {"windows": windows, "improving": signals, "plateau": not signals}


def review(root, g):
    cfg = read(root / "settings.json")
    rows = []
    for i in range(g - BLOCK + 1, g + 1):
        m = read(root / f"gen-{i:04}" / "metrics.json")
        v = m["validation"]
        s = m["self_play"]
        if (
            m["generation"] != i
            or v["simulations"] != 0
            or v["seed"] != cfg["validation_seed"]
            or v["games"] != cfg["validation_games"]
            or s["simulations"] != cfg["simulations"]
            or s["games"] != cfg["games"]
            or s["wins"] != s["reached"][3]
        ):
            raise ValueError("inconsistent validation or self-play history")
        rows.append(m)
    return {"generation": g, "span": SPAN, **trend(rows)}


def status(directory, phase, **fields):
    info = {"time": time.time(), "phase": phase, **fields}
    cli.write(directory / "monitor.json", info)
    print(json.dumps(info), flush=True)


def check(root):
    if (root / "STOP_AFTER_GENERATION").exists():
        raise InterruptedError("stop requested")
    if shutil.disk_usage(root).free < 2**30:
        raise OSError("less than 1 GiB free")


def wait_for_exit(root, cfg):
    marker = Path(f"{root}.exit")
    latest = None
    while True:
        if (root / "STOP_AFTER_GENERATION").exists():
            raise InterruptedError("stop requested")
        p = read(root / "progress.json")
        if p["latest"] != latest:
            latest = p["latest"]
            status(root, "observing", target=cfg["rounds"], **review(root, latest))
        if marker.exists() and marker.stat().st_size:
            p = read(root / "progress.json")
            if marker.read_text().strip() != "0" or p["latest"] != cfg["rounds"]:
                raise RuntimeError("trainer exited early or unsuccessfully")
            return p
        time.sleep(20)


def select_rate(root, g, cfg):
    """Fit on W-1 collections through g-1, holding out g in every branch."""
    import jax
    import jax.numpy as jnp

    folder = root / f"rate-trial-{g}"
    folder.mkdir()
    weights, gamma = network.load(root / f"gen-{g - 2:04}" / "model.npz")
    seed = cfg["seed"] + (g - 2) * cfg["games"]
    lr = read(root / f"gen-{g - 1:04}" / "metrics.json")["learning_rate"]
    study = cfg | {
        "window": cfg["window"] - 1,
        "validation_games": 2048,
        "validation_seed": 40000000,
    }
    (boards, other, probes), _ = budget.load_replay(root, g - 1, study, 131072, seed)
    zeros = jax.tree.map(jnp.zeros_like, weights)
    scores = {}
    report = {}
    steps = cfg["steps"]
    if steps % 1000 or 131072 % cfg["train_batch"]:
        raise ValueError("trial needs whole blocks and probe batches")
    for fraction in (1.0, 0.5, 0.2):
        state = (weights, zeros, zeros)
        losses = []
        for tick in range(0, steps, 1000):
            state, stats = budget.block(
                state,
                boards,
                other,
                jax.random.key(seed),
                lr,
                cfg["train_batch"],
                steps,
                tick,
                1000,
                start_fraction=fraction,
            )
            if not np.isfinite(np.asarray(stats)).all():
                raise FloatingPointError("nonfinite training")
            sample = np.asarray(budget.evaluate(state[0], probes)).reshape(2, -1, 5)
            losses.append(sample[:, :, 0].mean(1, dtype=np.float64).tolist())
        games = budget.greedy(state[0], gamma, study)
        np.testing.assert_array_equal(games[:, 0], np.arange(40000000, 40002048))
        np.save(folder / f"scores-{fraction}.npy", games)
        scores[fraction] = games[:, 1]
        report[str(fraction)] = {
            "mean": float(scores[fraction].mean()),
            "train_valid": losses,
        }
        cli.write(folder / "results.json", report)
    boards.delete()
    other.delete()
    probes.delete()
    # Prefer the smoother schedule unless the other clearly wins on paired
    # deals or has lower validation loss by more than 0.0005.
    diff = scores[0.5] - scores[0.2]
    fraction = 0.2
    if (
        diff.mean() > 2 * diff.std() / math.sqrt(len(diff))
        or report["0.5"]["train_valid"][-1][1] + 0.0005
        < report["0.2"]["train_valid"][-1][1]
    ):
        fraction = 0.5
    return fraction


def restore(root, cfg, p):
    g = p["latest"]
    weights, gamma = network.load(root / f"gen-{g:04}" / "model.npz")
    if (
        gamma != cfg["discount"]
        or network.architecture_of(weights) != cfg["architecture"]
    ):
        raise ValueError("checkpoint mismatch")
    window = learn.Window(cfg["window"] * cfg["games"])
    for j in range(g - cfg["window"] + 1, g + 1):
        window.add(root / f"gen-{j:04}" / "self.bin", cfg["games"])
    v = read(root / f"gen-{p['best']:04}" / "metrics.json")["validation"]
    best = ((v["wins"], v["mean_score"]), p["best"])
    return weights, window, best


def extend(parent, cfg, p, *, fraction=None, forever=False):
    """Keep the actor alive across reviews. Training RNG stays on its old clock."""
    check(parent)
    first = p["latest"]
    weights, window, best = restore(parent, cfg, p)
    # At most batch active IDs beyond the completed count, plus chunk padding.
    start = (
        cfg.get("stream_seed", cfg["seed"])
        + (first - cfg.get("stream_offset", 0)) * cfg["games"]
        + cfg["batch"] * (cfg["chunk"] + 1)
    )
    limit = 2**32 - start - cfg["batch"] * (cfg["chunk"] + 1)
    if limit < BLOCK * cfg["games"]:
        raise ValueError("stream seed space exhausted")
    root = parent
    cfg = cfg | {"stream_seed": start, "stream_offset": first, "replay_offset": 0}
    if fraction is not None:
        root = parent / "successor"
        root.mkdir()
        best = None
        scratch = Path(tempfile.mkdtemp(prefix="threes-replay-", dir="/dev/shm"))
        if shutil.disk_usage(scratch).free < 12 * 2**30:
            raise OSError("insufficient scratch space for successor")
        cfg.update(
            parent=str(parent),
            replay_offset=first,
            start_fraction=fraction,
            replay_scratch=scratch,
            model=str(parent / f"gen-{first:04}" / "model.npz"),
            warm_start_replay=None,
            output=str(root),
        )
    cfg["forever"] = forever
    cfg["validation_interval"] = SPAN
    cfg["rounds"] = first + SPAN + BLOCK
    cli.write(root / "settings.json", cfg)
    actor_args = argparse.Namespace(**(cfg | {"seed": start}))

    def completed(metrics):
        i = metrics["generation"]
        status(
            parent,
            "successor" if fraction else "continuing",
            generation=i,
            target=None if forever else cfg["rounds"],
            validation=metrics["validation"]["mean_score"],
            wins=metrics["self_play"]["wins"],
            root=str(root),
        )
        check(parent)
        if fraction and shutil.disk_usage(scratch).free < 2**30:
            raise OSError("low replay scratch space")

    log = Path(f"{root}.log")
    with (
        log.open("a", buffering=1) as fp,
        redirect_stdout(fp),
        actor.Actor(actor_args, weights, first, cfg["discount"], limit) as producer,
    ):
        while True:
            if cfg["rounds"] - first > limit // cfg["games"]:
                raise ValueError("stream exhausted")
            args = argparse.Namespace(
                **(
                    cfg
                    | {
                        "output": root,
                        "seed": cfg["seed"] + p["latest"] * cfg["games"],
                    }
                )
            )
            weights, best = cli.generations(
                args,
                weights,
                cfg["discount"],
                p,
                best,
                window,
                producer,
                after_cycle=completed,
            )
            p = read(root / "progress.json")
            decision = review(root, p["latest"])
            cli.write(root / f"review-{p['latest']}.json", decision)
            status(parent, "review", root=str(root), **decision)
            if not forever and decision["plateau"]:
                return p
            cfg["rounds"] += BLOCK
            cli.write(root / "settings.json", cfg)


def supervise(root, successor, *, forever=False):
    import jax

    cfg = read(root / "settings.json")
    if not (
        cfg["continuous"]
        and cfg["prune_replay"]
        and not cfg.get("from_run")
        and cfg["validation_simulations"] == 0
    ):
        raise ValueError("expected a continuous zero-search validation run")
    if (root / "successor").exists():
        raise ValueError("successor already exists")
    if forever:
        # Resume a supervised job only at a validated boundary. The monitor
        # lock excludes other supervisors, but not the original trainer.
        p = read(root / "progress.json")
        phase = read(root / "monitor.json")["phase"]
        if (
            phase not in ("stopped", "plateau")
            or (root / f"gen-{p['latest'] + 1:04}").exists()
        ):
            raise RuntimeError("expected a stopped run with no partial generation")
        check(root)
        if jax.default_backend() != "gpu":
            raise RuntimeError("GPU unavailable")
        marker = Path(f"{root}.exit")
        if marker.exists():
            if marker.read_text().strip() != "0":
                raise RuntimeError("unsuccessful exit")
            marker.rename(root / f"exit-{p['latest']}")
        status(root, "resuming", generation=p["latest"])
        extend(root, cfg, p, forever=True)
        return
    p = wait_for_exit(root, cfg)
    check(root)
    decision = review(root, p["latest"])
    cli.write(root / f"review-{p['latest']}.json", decision)
    if (not decision["plateau"] or successor) and jax.default_backend() != "gpu":
        raise RuntimeError("GPU unavailable")
    if not decision["plateau"]:
        cli.write(root / f"settings-{p['latest']}.json", cfg)
        marker = Path(f"{root}.exit")
        marker.rename(root / f"exit-{p['latest']}")
        p = extend(root, cfg, p)
        marker.write_text("0\n")
    status(root, "plateau", generation=p["latest"])
    if successor:
        check(root)
        status(root, "rate_trial", generation=p["latest"])
        fraction = select_rate(root, p["latest"], cfg)
        check(root)
        # Start beyond every game ID used by the original and its extension.
        cfg = read(root / "settings.json")
        status(
            root, "starting_successor", generation=p["latest"], start_fraction=fraction
        )
        p = extend(root, cfg, p, fraction=fraction)
        status(root, "successor_plateau", generation=p["latest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--watch",
        action="store_true",
        help="wait for clean exit and continue if improving",
    )
    parser.add_argument(
        "--successor",
        action="store_true",
        help="run an LR trial and start one successor on a broad plateau",
    )
    parser.add_argument(
        "--forever",
        action="store_true",
        help="resume a stopped supervised run until STOP_AFTER_GENERATION",
    )
    opt = parser.parse_args()
    if opt.forever and (opt.watch or opt.successor):
        parser.error("--forever cannot be combined with --watch or --successor")
    root = opt.run.resolve()
    if opt.watch or opt.forever:
        with (root / "monitor.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                supervise(root, opt.successor, forever=opt.forever)
            except InterruptedError as exc:
                status(root, "stopped", reason=str(exc))
            except Exception as exc:
                status(root, "failed", error=str(exc))
                raise
    else:
        print(
            json.dumps(review(root, read(root / "progress.json")["latest"]), indent=2)
        )
