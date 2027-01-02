"""Stochastic PUCT. One tree per batch lane, one expansion per simulation.

A node's incoming edge is encoded by (parent, action, spawn line, candidate,
next hint). This is a collision-free key within a tree. Comparing a vector of
these keys avoids a dense [games,nodes,4,4,3,12] chance table. Replaying
transitions on descent also avoids storing a board and counter per node.
"""

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax, random

from . import game, network

OUTCOMES = 4 * 3 * 12
PUCT = 0.14


class OutcomeModel(NamedTuple):
    """A terminal utility on [0,1]. No per-move score or discount."""

    weights: dict
    # Consecutive tile ranks ending at 12,288. The network covers 192 and up.
    utility: jax.Array
    exploration: jax.Array


def outcome_model(weights, *, milestones=False, exploration=PUCT, utility=None):
    if utility is None:
        utility = (1, 2, 4, 8) if milestones else (0, 0, 0, 1)
    elif (
        milestones
        or not 1 <= len(utility) <= 7
        or not all(math.isfinite(v) and v >= 0 for v in utility)
        or not sum(utility)
    ):
        raise ValueError("invalid tile weights")
    return OutcomeModel(
        weights,
        jnp.asarray(utility, dtype=jnp.float32) / sum(utility),
        jnp.float32(exploration),
    )


def outcome_value(board, utility, predictions=None):
    reached = board.max(axis=-1, keepdims=True) >= jnp.arange(16 - len(utility), 16)
    # Achieved milestones cannot be lost. On terminal boards no more can be earned.
    probs = (
        reached.astype(jnp.float32)
        if predictions is None
        else jnp.where(reached, 1.0, predictions)
    )
    return jnp.clip(probs @ utility, 0.0, 1.0)


class Evaluation(NamedTuple):
    prior: jax.Array
    value: jax.Array
    points: jax.Array
    win: jax.Array
    # Only the scheduled V9 search stores an outgoing discount per node.
    discount: jax.Array | None = None


class Tree(NamedTuple):
    nodes: Evaluation
    tag: jax.Array
    gain: jax.Array
    visits: jax.Array
    total: jax.Array


class Result(NamedTuple):
    observation: jax.Array
    policy: jax.Array
    action: jax.Array
    visits: jax.Array
    total: jax.Array


def evaluate(weights, states, *, tiered_discount=False):
    legal, win, won_points = jax.vmap(game.actions)(states.board)
    obs = jax.vmap(game.observation)(states, legal)
    if network.scalar_score(weights):
        p, v = network.predict(weights, obs)
        points = (
            jax.vmap(game.score)(states.board)
            if network.discounted_gain(weights)
            else jnp.zeros_like(win)
        )
        # A winning swipe still inserts the pending card. Its line cannot
        # affect the score. Average the possible tile values for a bonus hint.
        offsets = jnp.arange(3)
        width = jnp.clip(states.hint - 3, 1, 3)
        inserted = jnp.asarray(game.POINTS)[
            jnp.maximum(0, states.hint[:, None] - offsets)
        ]
        expected = jnp.where(offsets < width[:, None], inserted, 0).sum(1) / width
        forced_value = (
            won_points - points + expected
            if network.discounted_gain(weights)
            else (won_points + expected) / game.SCORE_SCALE
        )
    elif isinstance(weights, OutcomeModel):
        logits, y = network.forward(weights.weights, obs)
        p = jax.nn.softmax(logits)
        v = outcome_value(
            states.board,
            weights.utility,
            jax.nn.sigmoid(y[:, 7 - len(weights.utility) : 7]),
        )
        points = jnp.zeros_like(win)
        forced_value = 1.0
    else:
        p, v = network.predict(weights, obs)
        points = jax.vmap(game.score)(states.board)
        forced_value = won_points - points
    p = jnp.where(legal, jnp.maximum(p, 1e-6), 0.0)
    # Terminal lanes have no legal moves and their predictions are discarded.
    p /= jnp.maximum(p.sum(1, keepdims=True), 1e-6)
    discount = game.tiered_discount(states.board) if tiered_discount else None
    return obs, Evaluation(
        p, jnp.where(win >= 0, forced_value, v), points, win, discount
    )


def last_max(x):
    # Rust Iterator::max_by selects the last exact tie.
    return 3 - jnp.argmax(x[..., ::-1], axis=-1)


def scaled_utility(node, q):
    """Scale only the selection term, relative to this position's gain forecast."""
    scale = jnp.maximum(node.value, 128.0 + node.points / 12.0)
    return q / (q + scale)


def select(
    node, visits, total, root, *, probability=False, exploration=PUCT, scale_gain=False
):
    q = jnp.where(visits > 0, total / jnp.maximum(1, visits), node.value)
    prior = node.prior
    u = exploration * jnp.sqrt(visits.sum() + 1) * prior / (1 + visits)
    if scale_gain:
        # Unvisited moves also need their first-play estimate in selection units.
        puct = scaled_utility(node, q) + u
    else:
        puct = (q if probability else q / (q + 128.0 + node.points / 12.0)) + u
    uncovered = (prior > 0) & (visits == 0)
    coverage = jnp.where(uncovered, prior, -jnp.inf)
    return last_max(
        jnp.where(
            root & uncovered.any(), coverage, jnp.where(prior > 0, puct, -jnp.inf)
        )
    )


def descend(
    tree,
    root,
    key,
    root_choice=None,
    *,
    probability=False,
    exploration=PUCT,
    scale_gain=False,
):
    """Vmap masks lanes as soon as they hit an unseen outcome or terminate."""

    def step(carry):
        idx, state, rng, _, _, _ = carry
        node = jax.tree.map(lambda x: x[idx], tree.nodes)
        action = select(
            node,
            tree.visits[idx],
            tree.total[idx],
            idx == 0,
            probability=probability,
            exploration=exploration,
            scale_gain=scale_gain,
        )
        rng, sub = random.split(rng)
        draw = random.uniform(sub, (5,))
        if root_choice is not None:
            move, planned, use_draw = root_choice
            action = jnp.where(idx == 0, move, action)
            draw = jnp.where((idx == 0) & use_draw, planned, draw)
        forced = node.win >= 0
        action = jnp.where(forced, node.win, action)
        nxt, outcome = game.transition(state, action, draw)
        tag = (idx * 4 + action) * OUTCOMES + outcome
        match = tree.tag == tag
        done = forced | game.terminal(nxt.board)
        child = jnp.where(match.any() & ~done, jnp.argmax(match), -1)
        gain = (
            jnp.float32(0)
            if probability
            else jnp.where(forced, node.value, game.score(nxt.board) - node.points)
        )
        return child, nxt, rng, tag, gain, done

    _, state, _, tag, gain, done = lax.while_loop(
        lambda c: c[0] >= 0,
        step,
        (jnp.int32(0), root, key, jnp.int32(-1), jnp.float32(0), jnp.bool_(False)),
    )
    return state, tag, gain, done


def backup(tree, tag, gain, value, gamma):
    """Follow incoming edges to the root. Inactive lanes add zero."""
    lanes = jnp.arange(tag.shape[0])

    def step(carry):
        visits, total, edge, delta, v = carry
        active = edge >= 0
        pair = jnp.maximum(edge, 0) // OUTCOMES
        parent, action = pair // 4, pair % 4
        # A merge can cross a threshold midway down a simulated path.
        factors = tree.nodes.discount if tree.nodes is not None else None
        factor = gamma if factors is None else factors[lanes, parent]
        v = jnp.where(active, delta + factor * v, 0.0)
        visits = visits.at[lanes, parent, action].add(active.astype(jnp.int32))
        total = total.at[lanes, parent, action].add(v)
        return visits, total, tree.tag[lanes, parent], tree.gain[lanes, parent], v

    visits, total, *_ = lax.while_loop(
        lambda c: (c[2] >= 0).any(), step, (tree.visits, tree.total, tag, gain, value)
    )
    return tree._replace(visits=visits, total=total)


def initialize(root, keys, simulations, explore):
    """Apply root exploration once and reserve one slot per expansion."""
    batch = root.prior.shape[0]
    if explore:

        def noise(key):
            return -jnp.log(random.uniform(random.fold_in(key, 0), (4,), minval=1e-6))

        draws = jnp.where(root.prior > 0, jax.vmap(noise)(keys), 0.0)
        root = root._replace(
            prior=0.9 * root.prior + 0.1 * draws / draws.sum(1, keepdims=True)
        )

    shape = (batch, simulations + 1)

    def arena(x):
        return jnp.zeros((*shape, *x.shape[1:]), x.dtype).at[:, 0].set(x)

    initial = Tree(
        jax.tree.map(arena, root),
        jnp.full(shape, -1, jnp.int32),
        jnp.zeros(shape),
        jnp.zeros((*shape, 4), jnp.int32),
        jnp.zeros((*shape, 4)),
    )
    return root, initial


def grow(
    weights, states, keys, tree, start, stop, gamma, *, root_plan=None, scale_gain=False
):
    """Continue after start completed simulations until stop are complete."""
    probability = isinstance(weights, OutcomeModel)
    exploration = weights.exploration if probability else PUCT
    # Both terminal objectives use Q directly, with no intermediate gains.
    terminal_score = network.final_score(weights)
    if scale_gain and not network.discounted_gain(weights):
        raise ValueError("full-tree scaling requires discounted gain")
    if network.discounted_gain(weights):
        # Pin the objective even when a caller uses the legacy search default.
        gamma = game.GAIN_DISCOUNT
    walk = jax.vmap(
        partial(
            descend,
            probability=probability or terminal_score,
            exploration=exploration,
            scale_gain=scale_gain,
        )
    )

    def simulate(i, tree):
        sub = jax.vmap(random.fold_in, in_axes=(0, None))(keys, i)
        if root_plan is None:
            leaf, tag, gain, done = walk(tree, states, sub)
        else:
            if not network.discounted_gain(weights):
                raise ValueError("root experiments require discounted gain")
            choice, weight = root_plan(tree.visits[:, 0], tree.total[:, 0])
            leaf, tag, gain, done = walk(tree, states, sub, choice)
        _, node = evaluate(
            weights, leaf, tiered_discount=tree.nodes.discount is not None
        )
        # Terminal transitions get a backup but no searchable child.
        tree = tree._replace(
            nodes=jax.tree.map(lambda x, y: x.at[:, i].set(y), tree.nodes, node),
            tag=tree.tag.at[:, i].set(jnp.where(done, -1, tag)),
            gain=tree.gain.at[:, i].set(gain),
        )
        if terminal_score:
            terminal = jax.vmap(game.score)(leaf.board) / game.SCORE_SCALE
            return backup(tree, tag, gain, jnp.where(done, terminal, node.value), 1.0)
        if probability:
            terminal = outcome_value(leaf.board, weights.utility)
            return backup(tree, tag, gain, jnp.where(done, terminal, node.value), 1.0)
        value = jnp.where(done, 0.0, node.value)
        if root_plan is not None and weight is not None:
            # Only the first evaluation of each distinct root outcome is
            # stratified. Its incoming edge is necessarily at the root.
            # Scale this contribution alone, never the stored edge reward.
            gain = gain * weight
            value = value * weight
        return backup(tree, tag, gain, value, gamma)

    return lax.fori_loop(start + 1, stop + 1, simulate, tree)


def finish(obs, root, states, keys, visits, total, simulations, explore):
    """Select an action from the root visit counts at a given budget."""
    policy = visits / simulations if simulations else root.prior
    policy = jnp.where(root.win[:, None] >= 0, jax.nn.one_hot(root.win, 4), policy)
    best = policy == policy.max(1, keepdims=True)
    action = last_max(jnp.where(best, root.prior, -1.0))
    if explore:

        def sample(key):
            return random.uniform(random.fold_in(key, simulations + 1), (2,))

        u = jax.vmap(sample)(keys)
        # Sample proportional to mass even in the presence of FP rounding.
        cdf = policy.cumsum(1)
        choice = jnp.argmax(cdf > u[:, 1:2] * cdf[:, -1:], axis=1)
        action = jnp.where((states.moves < 24) & (u[:, 0] < 0.25), choice, action)
    return Result(obs, policy, action, visits, total)


def search(
    weights,
    states,
    keys,
    simulations,
    gamma=0.98,
    explore=False,
    *,
    tiered_discount=False,
):
    """Trace inside jit with static search budget and exploration mode."""
    if tiered_discount and not network.discounted_gain(weights):
        raise ValueError("scheduled discount requires a gain model")
    obs, root = evaluate(weights, states, tiered_discount=tiered_discount)
    if simulations == 0 and not explore:
        # Measure the raw policy. Even immediate wins must be picked by the CNN.
        zeros = jnp.zeros_like(root.prior)
        return Result(
            obs, root.prior, last_max(root.prior), zeros.astype(jnp.int32), zeros
        )
    root, tree = initialize(root, keys, simulations, explore)
    tree = grow(weights, states, keys, tree, 0, simulations, gamma)
    return finish(
        obs,
        root,
        states,
        keys,
        tree.visits[:, 0],
        tree.total[:, 0],
        simulations,
        explore,
    )
