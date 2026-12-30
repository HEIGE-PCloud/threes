"""Opt-in PUCT experiments with the reference random stream and backup.

Make simulations, explore and variant static when using jax.jit. Each incoming
tag occurs at most once: an existing transition is followed instead of inserted
again, and terminal transitions are never inserted. This lets us find a child
with one integer reduction and defer terminal checks until the first miss.
"""

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from . import game
from . import search as base

VARIANTS = ("compact", "line_lut")
_SHIFTS = np.arange(4, dtype=np.int32) * 4


@cache
def _line_table():
    """128 KiB lookup indexed by four ranks in destination-first order."""
    lines = (np.arange(65536, dtype=np.int32)[:, None] >> _SHIFTS) & 15
    dest = lines[:, 0]
    out = []
    for src in lines[:, 1:].T:
        slide = (src != 0) & ((dest == 0) | game.mergeable(src, dest))
        merged = np.where(dest == 0, src, np.maximum(3, src + 1))
        out.append(np.where(slide, merged, dest))
        dest = np.where(slide, 0, src)
    return (np.stack([*out, dest], axis=1) << _SHIFTS).sum(1).astype(np.uint16)


def _lookup_transition(state, action, u):
    # Keep each line packed through spawn. The trailing cell of a changed
    # line is empty, so the incoming rank goes into the high nibble.
    lines = state.board[jnp.asarray(game.LINES)[action]]
    shifts = jnp.asarray(_SHIFTS)
    packed = (lines << shifts).sum(1)
    moved = jnp.asarray(_line_table())[packed].astype(jnp.int32)
    changed = moved != packed
    line = jnp.argmax(jnp.cumsum(changed) > u[0] * changed.sum())
    width = jnp.clip(state.hint - 3, 1, 3)
    offset = (u[1] * width).astype(jnp.int32)
    moved = moved.at[line].set((moved[line] & 0xFFF) | ((state.hint - offset) << 12))
    flat = ((moved[:, None] >> shifts) & 15).reshape(16)
    board = flat[jnp.asarray(game.INVERSE)[action]]
    nxt = game.draw(state, board, u[2:])
    return nxt, (line * 3 + offset) * 12 + nxt.hint - 1


def _descend(tree, state, key, transition):
    ids = jnp.arange(tree.tag.shape[0], dtype=jnp.int32)

    def step(carry):
        idx, state, rng, _ = carry
        node = jax.tree.map(lambda x: x[idx], tree.nodes)
        action = base.select(node, tree.visits[idx], tree.total[idx], idx == 0)
        action = jnp.where(node.win >= 0, node.win, action)
        rng, sub = random.split(rng)
        nxt, outcome = transition(state, action, random.uniform(sub, (5,)))
        tag = (idx * 4 + action) * base.OUTCOMES + outcome
        child = jnp.max(jnp.where(tree.tag == tag, ids, -1))
        return child, nxt, rng, tag

    _, leaf, _, tag = lax.while_loop(
        lambda c: c[0] >= 0, step, (jnp.int32(0), state, key, jnp.int32(-1))
    )
    return leaf, tag


def search(
    weights, states, keys, simulations, gamma=0.98, explore=False, variant="compact"
):
    """Same Result and PUCT rules as search.search, with compact tree storage."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown tree variant: {variant}")
    if simulations == 0:
        return base.search(weights, states, keys, simulations, gamma, explore)
    transition = _lookup_transition if variant == "line_lut" else game.transition
    obs, root = base.evaluate(weights, states)
    # Only indices 0..S-1 can be parents. With S=256, the reduction now fits
    # exactly 256 slots per lane. Drop the final expansion after evaluating it.
    root, tree = base.initialize(root, keys, simulations - 1, explore)
    lanes = jnp.arange(len(keys))
    descend = jax.vmap(_descend, in_axes=(0, 0, 0, None))

    def simulate(i, tree):
        sub = jax.vmap(random.fold_in, in_axes=(0, None))(keys, i)
        leaf, tag = descend(tree, states, sub, transition)
        _, node = base.evaluate(weights, leaf)
        parent = tag // (4 * base.OUTCOMES)
        forced = tree.nodes.win[lanes, parent] >= 0
        done = forced | jax.vmap(game.terminal)(leaf.board)
        gain = jnp.where(
            forced,
            tree.nodes.value[lanes, parent],
            node.points - tree.nodes.points[lanes, parent],
        )

        def insert(x, y):
            return x.at[:, i].set(y, mode="drop")

        tree = tree._replace(
            nodes=jax.tree.map(insert, tree.nodes, node),
            tag=insert(tree.tag, jnp.where(done, -1, tag)),
            gain=insert(tree.gain, gain),
        )
        return base.backup(tree, tag, gain, jnp.where(done, 0.0, node.value), gamma)

    tree = lax.fori_loop(1, simulations + 1, simulate, tree)
    return base.finish(
        obs,
        root,
        states,
        keys,
        tree.visits[:, 0],
        tree.total[:, 0],
        simulations,
        explore,
    )
