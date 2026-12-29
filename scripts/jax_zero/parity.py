"""Check arrays against consecutive actual Rust game states in a score replay."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import game, learn, network


def check(path, samples):
    rows = learn.read(path)
    ends = np.flatnonzero(rows[:, 31] == 1)
    starts = np.r_[0, ends[:-1] + 1]
    moves = rows[starts, 31].repeat(rows[starts, 31].astype(int)) - rows[:, 31]
    idx = np.flatnonzero(rows[:, 31] > 1)
    idx = np.random.default_rng(0).choice(idx, min(samples, len(idx)), replace=False)
    x = rows[idx]
    s = game.State(x[:, :16], x[:, 16] + 1, x[:, 17:20] * 4, moves[idx], x[:, 21] * 21)
    s = jax.tree.map(lambda a: jnp.asarray(np.rint(a), jnp.int32), s)
    y = rows[idx + 1]

    # Recover which direction and eligible line spawned the observed tile.
    def check_step(state, following):
        legal, _, _ = game.actions(state.board)

        def match(a):
            after, changed = game.swipe(state.board, a)
            spawned = following[:16] - after
            matches = (spawned != 0).sum() == 1
            pos = jnp.argmax(spawned)
            line = jnp.argmax(jnp.asarray(game.LINES)[a, :, 3] == pos)
            slot = (jnp.cumsum(changed)[line] - 0.5) / jnp.maximum(1, changed.sum())
            width = jnp.clip(state.hint - 3, 1, 3)
            offset = (state.hint - spawned[pos] + 0.5) / width
            hint = following[16] + 1
            largest = following[:16].max()
            bonus = hint >= 4
            normal = jnp.clip(hint.astype(int) - 1, 0, 2)
            counts = state.ordinary
            draw = (jnp.cumsum(counts)[normal] - 0.5 * counts[normal]) / counts.sum()
            win = (largest - 3 - hint + 0.5) / jnp.maximum(1, largest - 8)
            u = jnp.stack(
                [
                    slot,
                    offset,
                    jnp.where(bonus, 0.0, 0.999),
                    jnp.where(bonus, win, 0.0),
                    jnp.where(bonus, 0.0, draw),
                ]
            )
            nxt, _ = game.transition(state, a, u)
            obs = game.observation(nxt, game.actions(nxt.board)[0])
            return (
                legal[a]
                & matches
                & (u >= 0).all()
                & (u < 1).all()
                & (jnp.abs(obs - following[:26]) < 1e-6).all()
            )

        return game.observation(state, legal), jax.vmap(match)(jnp.arange(4)).any()

    obs, valid = jax.jit(jax.vmap(check_step))(s, y)
    np.testing.assert_allclose(obs, x[:, :26], atol=1e-6)
    np.testing.assert_array_equal(valid, True)
    print(
        f"Matched {len(x)} Rust observations and transitions, including {(x[:, 16] >= 3).sum()} bonus hints."
    )
    return x[:, :26]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="NPZ containing x and prediction from MLX"
    )
    args = parser.parse_args()
    check(args.replay, args.samples)
    if args.reference:
        if not args.model:
            parser.error("--reference requires --model")
        with np.load(args.reference) as f:
            weights = network.load(args.model)[0]
            p, v = jax.jit(network.predict)(weights, f["x"])
            pred = np.column_stack([p, v])
            np.testing.assert_allclose(pred, f["prediction"], rtol=2e-4, atol=2e-5)
            value = jax.jit(learn.loss)(weights, f["rows"])
            np.testing.assert_allclose(value, f["loss"], rtol=1e-5)
            print(f"Matched {len(p)} MLX predictions and loss {float(value):.6f}.")
