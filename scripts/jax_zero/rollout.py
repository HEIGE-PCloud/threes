"""Compiled chunks of complete decisions. Only completed chunks cross to Python."""

import time
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from . import budget_search, game, search, training_search

MIXED_TREES = budget_search.MODES
FAST_SIMULATIONS = 64
ENDGAME_TREE = "root-scaled-endgame"
DISCOUNT_TREE = "root-scaled-endgame-discount"
ENDGAME_TREES = (ENDGAME_TREE, DISCOUNT_TREE)


class Stream(NamedTuple):
    ids: jax.Array
    states: game.State
    next_id: jax.Array


class Step(NamedTuple):
    ids: jax.Array
    rows: jax.Array
    points: jax.Array
    rank: jax.Array
    done: jax.Array


def deal(ids):
    return jax.vmap(lambda i: game.opening(random.fold_in(random.key(i), 0)))(ids)


@partial(jax.jit, static_argnames=("batch",))
def start(seed, batch):
    ids = seed + jnp.arange(batch, dtype=jnp.uint32)
    return Stream(ids, deal(ids), seed + jnp.uint32(batch))


def full_lanes(batch):
    return max(1, batch // 4)


def policy(weights, states, keys, simulations, gamma, explore, tree="baseline"):
    """Resolve a static search choice, returning the result and full-budget mask."""
    if isinstance(tree, training_search.Plan):
        return training_search.run(
            weights, states, keys, simulations, gamma, explore, tree
        )
    if tree in MIXED_TREES:
        return budget_search.capped(
            weights,
            states,
            keys,
            fast=FAST_SIMULATIONS,
            full=simulations,
            keep=full_lanes(len(keys)),
            mode=tree,
            gamma=gamma,
            explore=explore,
        )
    if tree == "root-scaled" or tree in ENDGAME_TREES:
        from . import root_trial

        if tree in ENDGAME_TREES:
            return root_trial.endgame(
                weights,
                states,
                keys,
                simulations,
                explore,
                tiered_discount=tree == DISCOUNT_TREE,
            )
        result = root_trial.run(
            weights, states, keys, simulations, method="scaled", explore=explore
        )
    elif tree == "baseline":
        result = search.search(weights, states, keys, simulations, gamma, explore)
    else:
        from . import fast_tree

        result = fast_tree.search(
            weights, states, keys, simulations, gamma, explore, tree
        )
    return result, jnp.ones_like(result.action, dtype=bool)


def advance(
    stream,
    weights,
    simulations,
    gamma,
    explore,
    tree="baseline",
    *,
    refill=True,
    frozen_search=None,
):
    ids, states, next_id = stream

    # Each game has distinct streams for search and real draws. Both depend
    # only on game ID and move, never batch order or other games' lengths.
    def keys(i, t):
        return random.split(random.fold_in(random.key(i), t + 1))

    pair = jax.vmap(keys)(ids, states.moves)
    # The mixed-budget experiment retains every policy label, including fast
    # searches. The mask is only needed by diagnostics and drops out of the JIT.
    if frozen_search is None:
        result, _ = policy(
            weights, states, pair[:, 0], simulations, gamma, explore, tree
        )
    else:
        if explore or refill or tree != "baseline":
            raise ValueError("experimental search requires frozen evaluation")
        result = frozen_search(weights, states, pair[:, 0], simulations)
    draws = jax.vmap(lambda k: random.uniform(k, (5,)))(pair[:, 1])
    after, _ = jax.vmap(game.transition)(states, result.action, draws)
    done = jax.vmap(game.terminal)(after.board)
    rows = jnp.concatenate([result.observation, result.policy], axis=1)
    event = Step(ids, rows, jax.vmap(game.score)(after.board), after.board.max(1), done)

    if not refill:
        # Idle lanes repeat their final legal move until compaction. The game
        # key and move index stay fixed, and the collector keeps only the first
        # terminal event. Never start a replacement deal in a frozen cohort.
        def keep(old, new):
            return jnp.where(done.reshape((-1,) + (1,) * (old.ndim - 1)), old, new)

        return stream._replace(states=jax.tree.map(keep, states, after)), event

    def replace(_):
        offset = done.astype(jnp.uint32).cumsum()
        new_ids = jnp.where(done, next_id + offset - 1, ids)

        def reset(old, new):
            return jnp.where(done.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)

        return Stream(
            new_ids, jax.tree.map(reset, after, deal(new_ids)), next_id + offset[-1]
        )

    return lax.cond(
        done.any(), replace, lambda _: Stream(ids, after, next_id), None
    ), event


@partial(jax.jit, static_argnames=("simulations", "explore", "moves", "record", "tree"))
def chunk(stream, weights, simulations, gamma, explore, moves, record, tree="baseline"):
    def step(stream, _):
        stream, event = advance(stream, weights, simulations, gamma, explore, tree)
        return stream, event if record else event.done.sum()

    return lax.scan(step, stream, None, length=moves)


def benchmark(weights, gamma, seed, batch, simulations, moves, repeats, explore):
    stream = start(jnp.uint32(seed), batch)
    args = weights, simulations, gamma, explore, moves, False
    t = time.perf_counter()
    stream, _ = jax.block_until_ready(chunk(stream, *args))
    warmup = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(repeats):
        stream, _ = chunk(stream, *args)
    jax.block_until_ready(stream)
    elapsed = time.perf_counter() - t
    decisions = batch * moves * repeats
    return {
        "warmup_seconds": warmup,
        "seconds": elapsed,
        "decisions": decisions,
        "decisions_per_second": decisions / elapsed,
        "simulations_per_second": simulations * decisions / elapsed,
    }


def finish(parts, gamma):
    """Build the 34-column score replay after an episode terminates."""
    turns = np.concatenate([p.rows for p in parts])
    points = np.concatenate([p.points for p in parts])
    labels = np.empty((len(turns), 34), dtype="f")
    labels[:, :30] = turns
    labels[:, 30] = parts[-1].rank[-1]
    labels[:, 31] = np.arange(len(turns), 0, -1)
    labels[:, 32] = points[-1]
    start_points = game.POINTS[turns[0, :16].astype(int)].sum()
    gains = np.diff(points, prepend=start_points).astype("f")
    future = np.float32(0.0)
    for i in reversed(range(len(gains))):
        future = gains[i] + np.float32(gamma) * future
        labels[i, 33] = future
    return labels


def episodes(weights, gamma, seed, games, batch, simulations, moves, explore):
    """Use every requested seed, including stragglers. Ignore out-of-range IDs."""
    stream = start(jnp.uint32(seed), min(batch, games))
    pending = {}
    remaining = games
    while remaining:
        stream, events = chunk(
            stream, weights, simulations, gamma, explore, moves, True
        )
        events = jax.device_get(events)
        if not np.isfinite(events.rows).all():
            raise FloatingPointError("nonfinite self-play output")
        for lane in range(events.ids.shape[1]):
            start_at = 0
            for end in np.r_[np.flatnonzero(events.done[:, lane]) + 1, moves]:
                if start_at == end:
                    continue
                game_id = int(events.ids[start_at, lane])
                if game_id >= seed + games:
                    break
                part = Step(*(v[start_at:end, lane].copy() for v in events))
                pending.setdefault(game_id, []).append(part)
                if part.done[-1]:
                    yield game_id, finish(pending.pop(game_id), gamma)
                    remaining -= 1
                start_at = end
        # Compile a few smaller shapes for a finite run's long tail. Preserve
        # unfinished requested games, even when their lane moves in the batch.
        width = len(stream.ids)
        if width >= 32 and 0 < remaining <= width // 4:
            order = jnp.argsort(stream.ids)[: width // 4]
            stream = Stream(
                stream.ids[order],
                jax.tree.map(lambda a, order=order: a[order], stream.states),
                stream.next_id,
            )
