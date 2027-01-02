"""V8 search ablations and the root-scaled PUCT teacher for V9."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from . import budget_search, game, network, search

SCALED = ("scaled", "full-tree")
METHODS = (*SCALED, "halving", "stratified")
# (minimum pre-move rank, total visits), in increasing order.
ENDGAME_STAGES = ((13, 384), (14, 512))


def utility(node, visits, total):
    """Center the saturating selection curve near the predicted remaining gain."""
    q = jnp.where(visits > 0, total / jnp.maximum(visits, 1), node.value)
    return search.scaled_utility(node, q)


def scaled_action(node, visits, total):
    # Reuse the ordinary PUCT exploration term, legal mask and root coverage.
    q = utility(node, visits, total)
    return search.select(node, visits, q * visits, True, probability=True)


def scaled_plan(root, visits, total):
    action = jax.vmap(scaled_action)(root, visits, total)
    return (action, jnp.zeros((len(action), 5)), jnp.zeros_like(action, bool)), None


def endgame(
    weights,
    states,
    keys,
    simulations,
    explore,
    *,
    widths=(4608, 2304),
    tiered_discount=False,
):
    """Extend V9 searches at 3,072 and 6,144 without capping eligible lanes."""
    if simulations != 256 or not network.discounted_gain(weights):
        raise ValueError("expected V9 with a 256-simulation base")
    if len(widths) != len(ENDGAME_STAGES) or min(widths) < 1:
        raise ValueError("expected one positive batch width per extension")
    obs, root = search.evaluate(weights, states, tiered_discount=tiered_discount)
    root, tree = search.initialize(root, keys, simulations, explore)
    ranks = states.board.max(1)

    def stage(inputs, arena, start, stop, level):
        observations, nodes, boards, rng, largest = inputs
        arena = search.grow(
            weights,
            boards,
            rng,
            arena,
            start,
            stop,
            game.GAIN_DISCOUNT,
            root_plan=partial(scaled_plan, nodes),
        )
        result = search.finish(
            observations,
            nodes,
            boards,
            rng,
            arena.visits[:, 0],
            arena.total[:, 0],
            stop,
            explore,
        )
        if level == len(ENDGAME_STAGES):
            return result
        rank, budget = ENDGAME_STAGES[level]
        eligible = largest >= rank
        batch = len(rng)
        width = min(widths[level], batch)
        # The inference shape is static, but the GPU can run multiple batches
        # or skip this stage entirely. Padding is excluded from later stages.
        size = ((batch + width - 1) // width) * width
        indices = jnp.nonzero(eligible, size=size, fill_value=batch)[0]

        def extend(i, output):
            targets = lax.dynamic_slice_in_dim(indices, i * width, width)
            lanes = jnp.minimum(targets, batch - 1)
            subset = jax.tree.map(lambda x: x[lanes], inputs[:-1])
            valid_ranks = jnp.where(targets < batch, largest[lanes], 0)
            compact = budget_search._compact(arena, lanes, budget - stop)
            longer = stage((*subset, valid_ranks), compact, stop, budget, level + 1)
            return jax.tree.map(
                lambda x, y: x.at[targets].set(y, mode="drop"), output, longer
            )

        batches = (eligible.sum() + width - 1) // width
        return lax.fori_loop(0, batches, extend, result)

    result = stage((obs, root, states, keys, ranks), tree, 0, simulations, 0)
    return result, ranks >= ENDGAME_STAGES[-1][0]


def ranking(node, visits, total):
    """Noise-free sequential halving with a prior plus transformed Q."""
    sigma = (50 + visits.max()) * utility(node, visits, total)
    return jnp.where(node.prior > 0, jnp.log(node.prior) + sigma, -jnp.inf)


def balanced(mask, prior, visits):
    least = jnp.where(mask, visits, jnp.iinfo(visits.dtype).max).min()
    return search.last_max(jnp.where(mask & (visits == least), prior, -1.0))


class Support(NamedTuple):
    lines: jax.Array
    width: jax.Array
    counts: jax.Array
    bonus: jax.Array
    windows: jax.Array
    hints: jax.Array
    size: jax.Array


def support(state, action):
    """Count nonzero-probability outcomes after one legal swipe."""
    after, changed = game.swipe(state.board, action)
    lines = changed.sum()
    width = jnp.clip(state.hint - 3, 1, 3)
    # A pending bonus is always smaller than the largest tile. An ordinary
    # insertion cannot make the board eligible for bonuses.
    largest = after.max()
    eligible = (state.moves + 1 >= 22) & (largest >= 7) & (state.slots > 0)
    bonus = jnp.where(eligible, 1.0 / jnp.maximum(state.slots, 1), 0.0)
    windows = jnp.where(eligible, jnp.maximum(1, largest - 8), 0)
    normal = jnp.where(bonus < 1.0, (state.ordinary > 0).sum(), 0)
    hints = normal + windows
    return Support(
        lines, width, state.ordinary, bonus, windows, hints, lines * width * hints
    )


def enumerate_draw(s, index):
    """Return one interior point of a chance cell and its probability times K.

    The first K draws visit all K cells once. Their *mean* equals the exact
    probability-weighted one-step estimate. Later samples are ordinary MCTS.
    """
    hint = index % s.hints
    line = index // (s.hints * s.width)
    offset = (index // s.hints) % s.width
    special = hint < s.windows
    ordinary = jnp.argmax(jnp.cumsum(s.counts > 0) > hint - s.windows)
    n = s.counts[ordinary]
    ticket = (jnp.cumsum(s.counts)[ordinary] - 0.5 * n) / s.counts.sum()
    windows = jnp.maximum(1, s.windows)
    p = jnp.where(special, s.bonus / windows, (1.0 - s.bonus) * n / s.counts.sum())
    draw = jnp.stack(
        [
            (line + 0.5) / jnp.maximum(1, s.lines),
            (offset + 0.5) / s.width,
            jnp.where(special, 0.5 * s.bonus, 0.5 * (1.0 + s.bonus)),
            jnp.where(special, (hint + 0.5) / windows, 0.5),
            jnp.where(special, 0.5, ticket),
        ]
    )
    return draw, s.hints * p


def chance(supports, move, visits, limit, win):
    s = jax.tree.map(lambda a: a[move], supports)
    index = visits[move]
    # Never take a partial enumeration, even for a rare wide bonus hint.
    use = (win < 0) & (s.size <= limit) & (index < s.size)
    draw, weight = enumerate_draw(s, jnp.where(use, index, 0))
    return draw, use, jnp.where(use, weight, 1.0)


def run(
    weights, states, keys, simulations, *, method, explore=False, tiered_discount=False
):
    if explore and method != "scaled":
        raise ValueError("only root-scaled PUCT is enabled for online training")
    if method not in METHODS or not network.discounted_gain(weights):
        raise ValueError("expected V8 and a known root experiment")
    if simulations < 8 or simulations % 2:
        raise ValueError("need two stages with at least four visits each")
    obs, root = search.evaluate(weights, states, tiered_discount=tiered_discount)
    root, tree = search.initialize(root, keys, simulations, explore)
    legal = root.prior > 0
    half = simulations // 2
    if method == "stratified":
        supports = jax.vmap(jax.vmap(support, in_axes=(None, 0)), in_axes=(0, None))(
            states, jnp.arange(4)
        )
        limit = half // legal.sum(1)

    def plan(mask, visits, total):
        if method in SCALED:
            return scaled_plan(root, visits, total)
        action = jax.vmap(balanced)(mask, root.prior, visits)
        if method == "stratified":
            draw, use, weight = jax.vmap(chance)(
                supports, action, visits, limit, root.win
            )
            return (action, draw, use), weight
        return (action, jnp.zeros((len(action), 5)), jnp.zeros_like(action, bool)), None

    def grow(tree, mask, start, stop):
        return search.grow(
            weights,
            states,
            keys,
            tree,
            start,
            stop,
            game.GAIN_DISCOUNT,
            root_plan=partial(plan, mask),
            scale_gain=method == "full-tree",
        )

    if method in SCALED:
        tree = grow(tree, legal, 0, simulations)
        return search.finish(
            obs,
            root,
            states,
            keys,
            tree.visits[:, 0],
            tree.total[:, 0],
            simulations,
            explore,
        )
    tree = grow(tree, legal, 0, half)
    scores = jax.vmap(ranking)(root, tree.visits[:, 0], tree.total[:, 0])
    top = lax.top_k(scores, 2)[1]
    finalists = legal & (top[:, :, None] == jnp.arange(4)).any(1)
    tree = grow(tree, finalists, half, simulations)
    visits, total = tree.visits[:, 0], tree.total[:, 0]
    final = jax.vmap(ranking)(root, visits, total)
    policy = jax.nn.softmax(jnp.where(finalists, final, -jnp.inf))
    policy = jnp.where(root.win[:, None] >= 0, jax.nn.one_hot(root.win, 4), policy)
    return search.Result(obs, policy, jax.vmap(search.last_max)(policy), visits, total)
