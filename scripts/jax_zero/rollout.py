"""Compiled chunks of complete decisions. Only completed chunks cross to Python."""

import time
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from . import game, search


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


def advance(stream, weights, simulations, gamma, explore):
    ids, states, next_id = stream

    # Each game has distinct streams for search and real draws. Both depend
    # only on game ID and move, never batch order or other games' lengths.
    def keys(i, t):
        return random.split(random.fold_in(random.key(i), t + 1))

    pair = jax.vmap(keys)(ids, states.moves)
    result = search.search(weights, states, pair[:, 0], simulations, gamma, explore)
    draws = jax.vmap(lambda k: random.uniform(k, (5,)))(pair[:, 1])
    after, _ = jax.vmap(game.transition)(states, result.action, draws)
    done = jax.vmap(game.terminal)(after.board)
    rows = jnp.concatenate([result.observation, result.policy], axis=1)
    event = Step(ids, rows, jax.vmap(game.score)(after.board), after.board.max(1), done)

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


@partial(jax.jit, static_argnames=("simulations", "explore", "moves", "record"))
def chunk(stream, weights, simulations, gamma, explore, moves, record):
    def step(stream, _):
        stream, event = advance(stream, weights, simulations, gamma, explore)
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
