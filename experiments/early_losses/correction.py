"""A frozen-search ablation. Correct only leaves that must lose next turn."""

import time
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from control import forced
from roots import chunked, keys, states
from scripts.jax_zero import game, network, search

baseline = search.evaluate


def final_gain(board, hint):
    swipes, spawn = jax.vmap(game.swipe, in_axes=(None, 0))(board, jnp.arange(4))
    score = jax.vmap(game.score)(swipes)
    width = jnp.clip(hint - 3, 1, 3)
    offsets = jnp.arange(3)
    bonus = (
        jnp.where(
            offsets < width, jnp.asarray(game.POINTS)[jnp.maximum(0, hint - offsets)], 0
        ).sum()
        / width
    )
    return jnp.where(spawn.any(1), score, -1).max() - game.score(board) + bonus


def corrected(w, s):
    obs, node = baseline(w, s)
    lost = jax.vmap(forced)(obs)
    exact = jax.vmap(final_gain)(s.board, s.hint)
    v = jnp.where(lost & (node.prior.sum(1) > 0), exact, node.value)
    return obs, node._replace(value=v)


@jax.jit
def solve(w, s, ids):
    result = search.search(w, s, keys(ids, s.moves)[:, 0], 256, 0.995, False)
    return result.action, result.visits, result.total


if __name__ == "__main__":
    assert jax.default_backend() == "gpu"
    w, g = network.load(Path("model.npz"))
    assert g == 0.995
    p = dict(np.load("positions.npz"))
    st = states(p["rows"], p["turn"])
    ix = np.flatnonzero(p["left"] == 1)
    post = jax.tree.map(lambda a: a[ix], st)
    hv, raw = baseline(w, post)
    _, fixed = corrected(w, post)
    assert int((raw.value != fixed.value).sum()) == 73
    print(
        "forced value median",
        np.median(np.asarray(fixed.value)[np.asarray(raw.value != fixed.value)]),
        flush=True,
    )

    def batch(i):
        return solve(w, jax.tree.map(lambda a: a[i], st), p["ids"][i])

    start = time.monotonic()
    # This process imports the frozen trial code. Patch only during tracing.
    with patch.object(search, "evaluate", corrected):
        a, n, t = chunked(batch, len(p["ids"]), 1024)
    assert np.all(n.sum(1) == 256) and np.isfinite(t).all()
    print(
        "changed",
        sum(a != np.load("root256.npz")["action"]),
        "elapsed",
        time.monotonic() - start,
        flush=True,
    )
    np.savez("corrected.npz", action=a, visits=n, total=t)
