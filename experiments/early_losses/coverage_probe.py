"""Count depths and terminal hits on the frozen 256-simulation replay."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from roots import chunked, keys, network, states
from scripts.jax_zero import search


@jax.jit
def trace(w, s, ids):
    # Same expansion/backup as search.search, with two extra arrays.
    rng = keys(ids, s.moves)[:, 0]
    _, root = search.evaluate(w, s)
    n = len(ids)
    shape = (n, 257)

    def arena(a):
        return jnp.zeros((*shape, *a.shape[1:]), a.dtype).at[:, 0].set(a)

    tree = search.Tree(
        jax.tree.map(arena, root),
        jnp.full(shape, -1, jnp.int32),
        jnp.zeros(shape),
        jnp.zeros((*shape, 4), jnp.int32),
        jnp.zeros((*shape, 4)),
    )

    def step(i, carry):
        tree, depth = carry
        sub = jax.vmap(random.fold_in, in_axes=(0, None))(rng, i)
        leaf, tag, gain, done = jax.vmap(search.descend)(tree, s, sub)
        parent = tag // (4 * search.OUTCOMES)
        level = depth[jnp.arange(n), parent] + 1
        _, node = search.evaluate(w, leaf)
        tree = tree._replace(
            nodes=jax.tree.map(lambda x, y: x.at[:, i].set(y), tree.nodes, node),
            tag=tree.tag.at[:, i].set(jnp.where(done, -1, tag)),
            gain=tree.gain.at[:, i].set(gain),
        )
        tree = search.backup(tree, tag, gain, jnp.where(done, 0.0, node.value), 0.995)
        return tree, depth.at[:, i].set(level)

    tree, depth = lax.fori_loop(1, 257, step, (tree, jnp.zeros(shape, dtype=jnp.int32)))
    return tree.visits[:, 0], depth[:, 1:], tree.tag[:, 1:] < 0


if __name__ == "__main__":
    assert jax.default_backend() == "gpu"
    w, _ = network.load(Path("model.npz"))
    p = dict(np.load("positions.npz"))
    st = states(p["rows"], p["turn"])

    def batch(i):
        return trace(w, jax.tree.map(lambda a: a[i], st), p["ids"][i])

    v, d, t = chunked(batch, len(p["ids"]), 1024)
    assert (d >= 1).all() and d.max() <= 256
    match = (v == np.load("root256.npz")["visits"]).all(1)
    print("identical visit vectors vs regular 256 rerun", sum(match), "of", len(match))
    hit = t.sum(1)
    top = d.max(1)
    print("maximum", top.max(), "mean depth", d.mean())
    for lo, hi in [
        (1, 1),
        (2, 2),
        (3, 5),
        (6, 10),
        (11, 20),
        (21, 50),
        (51, 500),
        (1, 500),
    ]:
        mask = (p["left"] >= lo) & (p["left"] <= hi)
        print(
            "left",
            lo,
            hi,
            "n",
            sum(mask),
            "zero hits",
            sum(hit[mask] == 0),
            "median terminal sims",
            np.median(hit[mask]),
            "max depth percentiles",
            np.percentile(top[mask], [10, 50, 90]),
        )
    risk = np.loadtxt("risk.csv", delimiter=",")
    r = risk[np.lexsort((risk[:, 0], risk[:, 1]))][:, 7:11]
    bad = r[np.arange(len(r)), p["action"]] - np.where(r < 0, 2, r).min(1) >= 0.0999999
    print(
        "bad moves",
        sum(bad),
        "zero hits",
        sum(hit[bad] == 0),
        "terminal sims",
        np.percentile(hit[bad], [0, 25, 50, 75, 100]),
    )
    print("last move hit rates", np.unique(hit[p["left"] == 1], return_counts=True))
    np.savez("coverage.npz", hit=hit, top=top, avg=d.mean(1), visits=v)
