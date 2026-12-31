"""Play a single mirrored deal. With no --play, only suggest the next swipe."""

import argparse
import fcntl
import hashlib
import json
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import game, network, search


def load_transformer(path):
    """Load the published EMA in its stored FP32 precision for CPU search."""
    from . import architecture_trial, v1_eval

    settings = json.loads((path.parent.parent / "settings.json").read_text())
    hashes = json.loads((path.parent / "hashes.json").read_text())
    if (
        settings["architecture"] != v1_eval.NAME
        or settings["discount"] != 0.995
        or settings["simulations"] != 256
        or path.name != "model.npz"
        or hashlib.sha256(path.read_bytes()).hexdigest() != hashes["model.npz"]
    ):
        raise ValueError(f"Invalid Transformer V1 checkpoint: {path}")
    return architecture_trial.load(path, v1_eval.NAME), settings["discount"]


def load_swipe_v4(path):
    """Use the V4 EMA and the same milestone objective as its self-play actor."""
    from . import architecture_trial, line_actor, line_model, line_online

    settings = json.loads((path.parent.parent / "settings.json").read_text())
    hashes = json.loads((path.parent / "hashes.json").read_text())
    if (
        settings["architecture"] != "swipe-line-v4"
        or settings["model"] != line_online.MODEL
        or settings["actor"] != line_actor.settings("baseline", 6)
        or settings["discount"] != 0.995
        or path.name != "model.npz"
        or hashlib.sha256(path.read_bytes()).hexdigest() != hashes["model.npz"]
    ):
        raise ValueError(f"Invalid Swipe-Line V4 checkpoint: {path}")
    template = line_model.initialize(0, **settings["model"])
    weights = architecture_trial.restore(path, template)
    # Like the Mac Transformer player, keep stored FP32 kernels on CPU.
    return search.outcome_model(weights, utility=line_actor.UTILITY), settings[
        "discount"
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--bridge", default="target/debug/iphone_zero")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--simulations", type=int, default=256)
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument("--transformer-v1", action="store_true")
    architecture.add_argument("--swipe-v4", action="store_true")
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    if args.simulations < 1:
        parser.error("--simulations must be positive")
    loader = load_transformer if args.transformer_v1 else network.load
    if args.swipe_v4:
        loader = load_swipe_v4
    weights, gamma = loader(args.model)
    if args.play:
        # Keep the lock until the bridge has exited, even across different journals.
        with open(f"{args.bridge}.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("A player is already controlling iPhone Mirroring")
            run(args, weights, gamma)
    else:
        run(args, weights, gamma)


def run(args, weights, gamma):
    @jax.jit
    def choose(w, state, key):
        return search.search(w, state, key, args.simulations, gamma, False)

    history = args.journal.read_text().splitlines() if args.journal.exists() else []
    with subprocess.Popen(
        [args.bridge], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as bridge:
        for line in history:
            record = json.loads(line)
            print(*record["board"], record["hint"], record["action"], file=bridge.stdin)
        print("LIVE", file=bridge.stdin, flush=True)
        turn = len(history)
        for line in bridge.stdout:
            score, done, encoded = line.split(" ", 2)
            obs = json.loads(encoded)
            board = list(map(int, obs[:16]))
            hint = int(obs[16]) + 1
            largest = 3 << (max(board) - 3) if max(board) >= 3 else max(board)
            if int(done):
                print("Finished", turn, score, largest, board)
                return
            state = game.State(
                jnp.array([board]),
                jnp.array([hint]),
                jnp.array([[round(v * 4) for v in obs[17:20]]]),
                jnp.array([turn]),
                jnp.array([round(obs[21] * 21)]),
            )
            keys = jax.random.split(jax.random.key(args.seed + turn), 1)
            jax.block_until_ready((state, keys))
            start = time.perf_counter()
            result = jax.device_get(choose(weights, state, keys))
            search_ms = 1000 * (time.perf_counter() - start)
            np.testing.assert_allclose(result.observation[0], obs, atol=1e-6)
            action = int(result.action[0])
            visits = result.visits[0].tolist()
            if sum(visits) != args.simulations or obs[22 + action] != 0:
                raise RuntimeError("Inconsistent search")
            print(
                turn,
                score,
                largest,
                "UDLR"[action],
                visits,
                f"{search_ms:.1f} ms",
                flush=True,
            )
            if not args.play:
                return
            record = {
                "board": board,
                "hint": hint,
                "turn": turn,
                "score": int(score),
                "action": action,
                "visits": visits,
                "largest": largest,
                "simulations": args.simulations,
                "search_ms": round(search_ms, 3),
                "warmup": turn == len(history),
            }
            print("MOVE", action, file=bridge.stdin, flush=True)
            if bridge.stdout.readline().strip() != "SENT":
                raise SystemExit(
                    "Arrow was not acknowledged. Check the phone before resuming."
                )
            record["sent_at"] = time.time()
            with args.journal.open("a") as journal:
                print(json.dumps(record), file=journal)
            turn += 1
        if bridge.wait():
            raise SystemExit(
                "Controller stopped. Check the last pending move before resuming."
            )


if __name__ == "__main__":
    main()
