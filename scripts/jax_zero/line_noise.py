"""Repeat the frozen V8 search with independent draws on identical public states."""

import fcntl
import shutil
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import (
    efficiency,
    game,
    line_actor,
    line_benchmark,
    line_distill,
    line_label_trial,
    root_report,
    search,
    v1,
)
from . import line_distill_data as data

ROOT = Path("../swipe-line-v8/run")
PANEL = Path("../swipe-distill-g12/results/held.npz")
CONTROL = Path("../swipe-search-g12/results/v8-g12-s256")
OUT = Path("results")
HELD = "1e1b9015c7cf0c52b52b34e3fe9f50331c8b86229d8873346467ab14041eff15"
BASE_CSV = "6150c6ddd9559960767ea1c0d04e42889e700702b0bbf07cb7220a1695e5ddfd"
BUDGETS = (256, 512, 1024)
REPEATS = 8
SEED = 913201000
BATCH = 8192


def keys_for(seed, ids, turns):
    def make(i, t):
        return jax.random.fold_in(jax.random.fold_in(jax.random.key(seed), i), t)

    return jax.vmap(make)(ids, turns)


@partial(jax.jit, static_argnames=("budgets",))
def nested(net, states, keys, budgets=BUDGETS):
    """Use identical simulation prefixes within a repeat and preserve tie breaks."""
    obs, node = search.evaluate(net, states)
    root, tree = search.initialize(node, keys, budgets[-1], False)

    def advance(t, limits):
        start, stop = limits
        t = search.grow(net, states, keys, t, start, stop, game.GAIN_DISCOUNT)
        return t, (t.visits[:, 0], t.total[:, 0])

    _, (visits, totals) = jax.lax.scan(
        advance, tree, (jnp.asarray((0, *budgets[:-1])), jnp.asarray(budgets))
    )
    out = [
        search.finish(obs, root, states, keys, visits[i], totals[i], n, False)
        for i, n in enumerate(budgets)
    ]
    return (
        obs,
        jnp.stack(
            [v.policy * n for v, n in zip(out, budgets, strict=True)], axis=1
        ).astype(jnp.uint16),
        jnp.stack([v.action for v in out], axis=1).astype(jnp.uint8),
    )


def guard():
    if (OUT / "STOP").exists():
        raise RuntimeError("stop requested")
    if (
        not (ROOT / "STOP").exists()
        or v1.read(ROOT / "live.json")["phase"] != "Stopped"
    ):
        raise RuntimeError("V8 must remain paused")
    if shutil.disk_usage(OUT).free < 1024**3:
        raise RuntimeError("low disk space")


def control(path, sims):
    cfg, ids, values = root_report.load(path)
    if (
        cfg["sha256"],
        cfg["simulations"],
        cfg["seed"],
        cfg["games"],
        cfg.get("root_method", "baseline"),
    ) != (data.TEACHER, sims, data.EVAL_SEED, data.GAMES, "baseline"):
        raise ValueError("different model, deals or search")
    if sims == 256 and v1.digest(path / "games.csv") != BASE_CSV:
        raise ValueError("incorrect control")
    return ids, values


def load():
    if v1.digest(PANEL) != HELD:
        raise ValueError("wrong held-out file")
    with np.load(PANEL, allow_pickle=False) as f:
        rows, ids, turns = f["rows"], f["ids"], f["turns"]
    data.check(rows)
    if len(rows) != data.HELD or len(
        np.unique(np.stack([ids, turns], axis=1), axis=0)
    ) != len(rows):
        raise ValueError("expected distinct game and turn pairs")
    if (
        ids.min() < data.EVAL_SEED
        or ids.max() >= data.EVAL_SEED + data.GAMES
        or turns.min() < 0
    ):
        raise ValueError("wrong game identities")
    return rows, ids, turns


def validate(counts, moves, rows, budgets=BUDGETS):
    if counts.shape != (len(rows), len(budgets), 4) or moves.shape != counts.shape[:2]:
        raise ValueError("bad shapes")
    if (counts.sum(-1) != np.array(budgets)).any() or (
        counts[:, 1:] < counts[:, :-1]
    ).any():
        raise ValueError("invalid nested counts")
    if np.any((rows[:, None, 22:26] < 0) & (counts > 0)) or (moves >= 4).any():
        raise ValueError("illegal action")
    selected = np.take_along_axis(counts, moves[..., None], axis=-1)[..., 0]
    if np.any(selected != counts.max(-1)):
        raise ValueError("move inconsistent with visits")


def main():
    guard()
    if jax.default_backend() != "gpu":
        raise RuntimeError("expected GPU")
    control(CONTROL, 256)
    config = data.verify_teacher(ROOT)
    rows, ids, turns = load()
    net = line_actor.model(line_benchmark.load_actor(ROOT, 12, config), 6)
    spec = {
        "revision": Path("study.revision").read_text().strip(),
        "teacher": data.TEACHER,
        "held_sha256": HELD,
        "control_sha256": BASE_CSV,
        "budgets": list(BUDGETS),
        "repeats": REPEATS,
        "seed": SEED,
        "positions": len(rows),
        "batch": BATCH,
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "exploration": False,
        "sampling": False,
        "discount": game.GAIN_DISCOUNT,
    }
    path = OUT / "manifest.json"
    manifest = v1.read(path) if path.exists() else {"settings": spec, "parts": {}}
    if manifest["settings"] != spec:
        raise ValueError("settings changed")
    v1.save(path, manifest)
    start = time.monotonic()

    def live(phase, **info):
        status = {
            "phase": phase,
            "time": time.time(),
            "elapsed": time.monotonic() - start,
            **info,
        }
        v1.save(OUT / "live.json", status)
        print(status, flush=True)

    live("Replaying original search")
    n = data.GAMES
    states = efficiency.decode(rows[:n], turns[:n])
    old = line_label_trial.replay_keys(ids[:n], turns[:n])
    obs, counts, moves = jax.device_get(nested(net, states, old))
    np.testing.assert_allclose(obs, rows[:n, :26], atol=1e-6)
    np.testing.assert_array_equal(counts[:, 0], rows[:n, 26:] * 256)
    validate(counts, moves, rows[:n])
    live("Original visits verified", positions=n)
    prior = line_distill.predict(net, rows)
    panel = OUT / "panel.npz"
    if "panel" not in manifest:
        np.savez(panel, ids=ids, turns=turns, prior=prior, legal=rows[:, 22:26] == 0)
        manifest["panel"] = v1.digest(panel)
        v1.save(path, manifest)
    if v1.digest(panel) != manifest["panel"]:
        raise ValueError("panel checksum failed")
    for r in range(REPEATS):
        dest = OUT / f"repeat-{r}.npz"
        if str(r) in manifest["parts"]:
            if v1.digest(dest) != manifest["parts"][str(r)]:
                raise ValueError("repeat checksum failed")
            continue
        parts = []
        for i in range(0, len(rows), BATCH):
            guard()
            s = slice(i, i + BATCH)
            states = efficiency.decode(rows[s], turns[s])
            keys = keys_for(SEED + r, ids[s], turns[s])
            obs, counts, moves = jax.device_get(nested(net, states, keys))
            np.testing.assert_allclose(obs, rows[s, :26], atol=1e-6)
            validate(counts, moves, rows[s])
            parts.append((counts, moves))
            live("Searching", repeat=r + 1, positions=i + len(counts), total=len(rows))
        counts, moves = map(np.concatenate, zip(*parts, strict=True))
        np.savez(dest, counts=counts, moves=moves)
        manifest["parts"][str(r)] = v1.digest(dest)
        v1.save(path, manifest)
    live("Complete", repeats=REPEATS)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
