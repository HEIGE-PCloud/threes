"""Array implementation of the public state in src/agents/zero.rs.

Single-position operations below are vmapped by search. Board and hint ranks
are 1..15 internally, with zero reserved for an empty cell.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

_grid = np.arange(16).reshape(4, 4)
# Rows in order of movement, with the destination end first. U, D, L, R.
LINES = np.stack([_grid.T, _grid.T[:, ::-1], _grid, _grid[:, ::-1]]).astype("i")
INVERSE = np.argsort(LINES.reshape(4, 16), axis=1).astype("i")
POINTS = np.array([0, 0, 0] + [3 ** (i - 2) for i in range(3, 16)], dtype="i")
# One 12,288 tile. A completed board can have more points than this.
SCORE_SCALE = int(POINTS[-1])
# V8 predicts future score gain in units of (current points + this floor).
# The floor keeps the opening well scaled even when no points have been earned.
GAIN_FLOOR = 25000
GAIN_DISCOUNT = 0.995
GAIN_TIERS = ((13, 0.998), (14, 1.0))


def tiered_discount(board, xp=jnp):
    """Per-swipe discount, from the largest rank BEFORE the swipe."""
    rank = board.max(axis=-1)
    result = xp.float32(GAIN_DISCOUNT)
    for minimum, gamma in GAIN_TIERS:
        result = xp.where(rank >= minimum, xp.float32(gamma), result)
    return result


def discount_settings():
    return {
        "base": GAIN_DISCOUNT,
        "tiers": [
            {"tile": 3 << (rank - 3), "discount": gamma} for rank, gamma in GAIN_TIERS
        ],
    }


def gain_scale(rows):
    """Positive state-only divisor. Never use future scores or game length."""
    board = rows[:, :16].astype(jnp.int32)
    return (GAIN_FLOOR + jnp.asarray(POINTS)[board].sum(1)).astype(jnp.float32)


class State(NamedTuple):
    board: jax.Array
    hint: jax.Array
    ordinary: jax.Array
    moves: jax.Array
    slots: jax.Array


def opening(key):
    deck_key, cell_key = random.split(key)
    deck = random.permutation(deck_key, jnp.arange(12) % 3 + 1)
    board = random.permutation(cell_key, jnp.pad(deck[:9], (0, 7)))
    counts = (deck[10:, None] == jnp.arange(1, 4)).sum(0)
    return State(board, deck[9], counts, jnp.int32(0), jnp.int32(21))


def score(board):
    return jnp.asarray(POINTS)[board].sum()


def mergeable(a, b):
    return ((a == b) & (a >= 3) & (a < 15)) | ((a + b == 3) & (a * b == 2))


def swipe(board, action):
    """One cell per tile. Only changed lines can receive the pending card."""
    lines = board[jnp.asarray(LINES)[action]]
    dest = lines[:, 0]
    out = []
    changed = jnp.zeros(4, bool)
    for i in range(1, 4):
        src = lines[:, i]
        slide = (src != 0) & ((dest == 0) | mergeable(src, dest))
        merged = jnp.where(dest == 0, src, jnp.maximum(3, src + 1))
        out.append(jnp.where(slide, merged, dest))
        dest = jnp.where(slide, 0, src)
        changed |= slide
    flat = jnp.stack([*out, dest], axis=1).reshape(16)
    return flat[jnp.asarray(INVERSE)[action]], changed


def actions(board):
    boards, changed = jax.vmap(swipe, in_axes=(None, 0))(board, jnp.arange(4))
    wins = (boards == 15).any(1)
    win = jnp.argmax(wins)
    return changed.any(1), jnp.where(wins.any(), win, -1), score(boards[win])


def observation(s, legal):
    cycle = jnp.maximum(s.moves + 1 - 22, 0) % 21
    return jnp.concatenate(
        [
            s.board,
            (s.hint - 1)[None],
            s.ordinary / 4,
            jnp.stack([cycle, s.slots]) / 21,
            jnp.where(legal, 0.0, -1000.0),
        ]
    )


def draw(s, board, u):
    """Condition on the observed history, marginalizing both hidden shuffles."""
    moves = s.moves + 1
    largest = board.max()
    eligible = (moves >= 22) & (largest >= 7) & (s.slots > 0)
    bonus = eligible & (u[0] * s.slots < 1)
    # Highest rank of a bonus window is in [6, largest-3], except
    # for the one short window when the largest tile is 48 or 96.
    windows = jnp.maximum(1, largest - 8)
    top = largest - 3 - (u[1] * windows).astype(jnp.int32)
    ticket = u[2] * s.ordinary.sum()
    normal = 1 + (ticket >= jnp.cumsum(s.ordinary)).sum()
    hint = jnp.where(bonus, top, normal)
    ordinary = s.ordinary - (hint == jnp.arange(1, 4))
    ordinary = jnp.where(ordinary.sum() == 0, 4, ordinary)
    slots = jnp.where(bonus, 0, s.slots - eligible)
    slots = jnp.where((moves >= 22) & ((moves - 21) % 21 == 0), 21, slots)
    return State(board, hint, ordinary, moves, slots)


def transition(s, action, u):
    """Five independent U[0,1) variates. Terminal next hints are unused."""
    after, changed = swipe(s.board, action)
    line = jnp.argmax(jnp.cumsum(changed) > u[0] * changed.sum())
    width = jnp.clip(s.hint - 3, 1, 3)
    offset = (u[1] * width).astype(jnp.int32)
    pos = jnp.asarray(LINES)[action, line, 3]
    board = after.at[pos].set(s.hint - offset)
    next_state = draw(s, board, u[2:])
    # Unique for a given parent/action. Distinct changed lines have
    # distinct empty insertion cells. The next hint determines the count.
    outcome = (line * 3 + offset) * 12 + next_state.hint - 1
    return next_state, outcome


def terminal(board):
    full = (board != 0).all()
    grid = board.reshape(4, 4)
    pair = (
        mergeable(grid[:-1], grid[1:]).any()
        | mergeable(grid[:, :-1], grid[:, 1:]).any()
    )
    return (board.max() == 15) | (full & ~pair)
