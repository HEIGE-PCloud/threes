"""Optional search budgets for the Transformer efficiency experiments.

Trace inside jit with budgets, fast, full, keep, mode and explore static.
Search keys stay attached to positions across compaction. Neural reductions
can still round differently at a smaller batch size on GPU.
"""

import jax
import jax.numpy as jnp
from jax import lax, random

from . import search

MODES = ("random", "adaptive", "endgame")


def snapshots(
    weights,
    states,
    keys,
    budgets=(32, 64, 128, 256),
    gamma=0.995,
    explore=False,
    *,
    root_keys=None,
    greedy=False,
):
    """Read targets along one trajectory. Optional shared root noise lets
    independent chance simulations assess repeatability of a changed move.
    """
    if not budgets or any(a >= b for a, b in zip((0, *budgets), budgets)):
        raise ValueError("expected strictly increasing positive budgets")
    obs, root = search.evaluate(weights, states)
    root, tree = search.initialize(
        root, keys if root_keys is None else root_keys, budgets[-1], explore
    )

    def step(tree, span):
        start, stop = span
        tree = search.grow(weights, states, keys, tree, start, stop, gamma)
        return tree, (tree.visits[:, 0], tree.total[:, 0])

    # A scan shares the compiled expansion loop across all the requested caps.
    spans = (jnp.asarray((0, *budgets[:-1])), jnp.asarray(budgets))
    _, (visits, totals) = lax.scan(step, tree, spans)
    return tuple(
        search.finish(
            obs, root, states, keys, visits[i], totals[i], n, explore and not greedy
        )
        for i, n in enumerate(budgets)
    )


def selected(visits, keys, keep, mode, boards=None):
    """Indices to continue. Use separate randomness for selection and search."""

    def draw(key):
        return random.uniform(random.fold_in(key, 0x40000000))

    priority = jax.vmap(draw)(keys)
    if mode in ("adaptive", "endgame"):
        # One visit of difference outweighs the random tiebreaker.
        top, _ = lax.top_k(visits, 2)
        priority = priority - (top[:, 0] - top[:, 1])
        if mode == "endgame":
            if boards is None:
                raise ValueError("endgame selection needs the current boards")
            # At 64 visits, root coverage gives every legal action a vote.
            # Prioritize 6,144+ positions with a choice, then break ties
            # by the visit margin within each group. Never exceed keep.
            late = (boards.max(1) >= 14) & (top[:, 1] > 0)
            priority = priority + late * (visits.sum(1) + 1)
    elif mode != "random":
        raise ValueError(f"unknown allocation mode: {mode}")
    return lax.top_k(priority, keep)[1]


def _compact(tree, indices, extra):
    """Gather only retained lanes, preserving all node and parent indices."""

    def extend(x, fill=0):
        widths = [(0, 0), (0, extra)] + [(0, 0)] * (x.ndim - 2)
        return jnp.pad(x[indices], widths, constant_values=fill)

    # A zero tag denotes a real child of action 0 at the root.
    return search.Tree(
        jax.tree.map(extend, tree.nodes),
        extend(tree.tag, -1),
        extend(tree.gain),
        extend(tree.visits),
        extend(tree.total),
    )


def capped(
    weights,
    states,
    keys,
    fast=64,
    full=256,
    keep=None,
    mode="adaptive",
    gamma=0.995,
    explore=False,
):
    """Return (search.Result, full_budget_mask) in the original batch order.

    All lanes run fast expansions. Only keep lanes run the remaining full-fast
    expansions, using their existing subtrees. keep defaults to a quarter of
    the batch, rounded down with a minimum of one. With exploration enabled,
    both budgets use the usual root noise and early visit sampling. The mask
    allows the learner to select full-budget positions for policy supervision.
    """
    batch = states.board.shape[0]
    if keep is None:
        keep = max(1, batch // 4)
    if not (0 < fast < full and 0 <= keep <= batch):
        raise ValueError("expected 0 < fast < full and 0 <= keep <= batch")
    if mode not in MODES:
        raise ValueError(f"unknown allocation mode: {mode}")
    if keep in (0, batch):
        cap = full if keep else fast
        result = search.search(weights, states, keys, cap, gamma, explore)
        return result, jnp.full((batch,), bool(keep))

    obs, root = search.evaluate(weights, states)
    root, tree = search.initialize(root, keys, fast, explore)
    tree = search.grow(weights, states, keys, tree, 0, fast, gamma)
    short = search.finish(
        obs, root, states, keys, tree.visits[:, 0], tree.total[:, 0], fast, explore
    )
    indices = selected(short.visits, keys, keep, mode, states.board)
    mask = jnp.zeros(batch, dtype=bool).at[indices].set(True)
    subset, subroot = jax.tree.map(lambda x: x[indices], (states, root))
    subkeys = keys[indices]
    compact = _compact(tree, indices, full - fast)
    large = search.grow(weights, subset, subkeys, compact, fast, full, gamma)
    long = search.finish(
        obs[indices],
        subroot,
        subset,
        subkeys,
        large.visits[:, 0],
        large.total[:, 0],
        full,
        explore,
    )
    return jax.tree.map(lambda x, y: x.at[indices].set(y), short, long), mask
