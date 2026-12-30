"""Run Rust agents on the JAX search trial's deals and per-move random keys.

Set PYTHONPATH to the codex/jax-search worktree. Only the public board
and hint go to Rust. The environment here owns the hidden draws.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
from jax import random
from scripts.jax_zero import game, rollout


@jax.jit
def advance(ids, states, actions):
    # Mirror rollout.advance without evaluating a neural search.
    def draw(i, t):
        _, key = random.split(random.fold_in(random.key(i), t + 1))
        return random.uniform(key, (5,))

    draws = jax.vmap(draw)(ids, states.moves)
    after, _ = jax.vmap(game.transition)(states, actions, draws)
    valid = jax.vmap(lambda b, a: game.swipe(b, a)[1].any())(states.board, actions)
    return (
        after,
        valid,
        jax.vmap(game.terminal)(after.board),
        jax.vmap(game.score)(after.board),
    )


def play(args, proc):
    stream = rollout.start(np.uint32(args.seed), args.games)
    states = stream.states
    active = np.ones(args.games, dtype=bool)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["seed", "moves", "score", "rank"])
    while active.any():
        obs = np.column_stack((states.board, states.hint)).astype(np.uint8)
        obs[~active] = 0
        proc.stdin.write(obs.tobytes())
        proc.stdin.flush()
        actions = np.frombuffer(proc.stdout.read(args.games), dtype=np.uint8)
        if actions.size != args.games or np.any(actions >= 4):
            raise RuntimeError("invalid or missing move frame from Rust")
        states, legal, done, scores = advance(stream.ids, states, actions)
        if not np.asarray(legal)[active].all():
            raise RuntimeError("blocked swipe in a live lane")
        for i in np.flatnonzero(active & np.asarray(done)):
            out.writerow(
                [
                    args.seed + i,
                    int(states.moves[i]),
                    int(scores[i]),
                    int(states.board[i].max()),
                ]
            )
            active[i] = False
            sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=30_000_000)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("agent", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.agent or args.games < 1 or not 0 <= args.seed <= 2**32 - args.games:
        parser.error("supply an agent and a nonempty range of uint32 seeds")
    binary = (
        Path(__file__).resolve().parents[1] / "target/release/examples/paired_moves"
    )
    with subprocess.Popen(
        [binary, str(args.games), *args.agent],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        play(args, proc)
        proc.stdin.close()
        if proc.wait():
            raise SystemExit(proc.returncode)
