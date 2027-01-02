"""V9 retains its checkpoint and discounts each edge from its pre-swipe board."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import (
    actor,
    budget_search,
    game,
    learn,
    line_online,
    line_train,
    rollout,
    root_trial,
    search,
    v1,
    v1_stream,
)
from .test_line_gain import tiny


def fixture():
    # The first episode crosses both boundaries. The second has one move.
    rows = np.zeros((5, 34), dtype="f")
    rows[:, 15] = [12, 13, 14, 14, 12]
    rows[3, 0] = 3
    rows[:, 31] = [4, 3, 2, 1, 1]
    rows[:, 32] = [600000] * 4 + [60000]
    rows[:, 26] = 1
    return learn.relabel(rows, 2, 0.995)


class DiscountTests(unittest.TestCase):
    def test_restore_labels(self):
        cfg = line_online.v9_settings("new", endgame_after=37, discount_after=93)
        plan = cfg.pop("discount_schedule")
        self.assertEqual(cfg, line_online.v9_settings("new", endgame_after=37))
        self.assertEqual(
            plan["tiers"],
            [{"tile": 3072, "discount": 0.998}, {"tile": 6144, "discount": 1.0}],
        )
        with self.assertRaises(ValueError):
            line_online.v9_settings("new", endgame_after=37, discount_after=35)
        old = fixture()
        new = line_online.replay_targets(old, 2, 93, plan)
        np.testing.assert_array_equal(new[:, :33], old[:, :33])
        np.testing.assert_array_equal(old, fixture())
        late = 600000 - 531441
        middle = 531441 - 177147 + 0.998 * late
        early = 177147 - 59049 + 0.995 * middle
        np.testing.assert_allclose(
            new[:, 33], [early, middle, late, late - 3, 951], rtol=1e-6
        )
        self.assertIs(new, line_online.replay_targets(new, 2, 94, plan))
        self.assertIs(old, line_online.replay_targets(old, 2, 93, None))
        with self.assertRaises(ValueError):
            line_online.replay_targets(old, 2, 94, plan)
        with self.assertRaises(ValueError):
            line_online.replay_targets(new, 2, 93, plan)

    def test_queued_games(self):
        stream = v1_stream.Games(123, 2)
        for k in range(2):
            stream.ready.append(actor.Episode(100 + k, 90, 92, fixture()[:4]))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            result, train, held = v1.collect(
                root,
                94,
                stream,
                tiny(),
                root,
                tree=rollout.DISCOUNT_TREE,
                train_games=1,
                held_games=1,
            )
            self.assertEqual(result["discount_schedule"], game.discount_settings())
            with v1_stream.compressed(root / "replay.zst", False) as f:
                for rows in (train, held):
                    line_train.check_gain(rows, tiered=True)
                    np.testing.assert_array_equal(v1_stream.get(f), rows)

    def test_each_parent_in_backup(self):
        boards = jnp.zeros((1, 3, 16), int).at[0, :, 5].set(jnp.array([12, 13, 14]))
        nodes = search.Evaluation(
            jnp.zeros((1, 3, 4)),
            jnp.zeros((1, 3)),
            jnp.zeros((1, 3)),
            jnp.full((1, 3), -1),
            game.tiered_discount(boards),
        )
        tree = search.Tree(
            nodes,
            jnp.array([[-1, 0, 4 * search.OUTCOMES]]),
            jnp.array([[0.0, 2.0, 3.0]]),
            jnp.zeros((1, 3, 4), int),
            jnp.zeros((1, 3, 4)),
        )
        tree = budget_search._compact(tree, jnp.array([0]), 2)
        result = jax.jit(search.backup)(
            tree,
            jnp.array([8 * search.OUTCOMES]),
            jnp.array([4.0]),
            jnp.array([100.0]),
            0.995,
        )
        middle = 3 + 0.998 * 104
        np.testing.assert_allclose(
            result.total[0, :3, 0], [2 + 0.995 * middle, middle, 104], rtol=1e-6
        )

    def test_compiled_schedule(self):
        weights = tiny()
        w, b = weights["gain"]
        weights["gain"] = jnp.zeros_like(w), jnp.full_like(b, 0.5)
        state = rollout.start(np.uint32(1234), 3).states
        ranks = jnp.array([12, 13, 14])
        state = state._replace(
            board=jnp.zeros_like(state.board).at[:, 5].set(ranks),
            hint=jnp.full((3,), 3),
        )
        keys = jax.random.split(jax.random.key(432), 3)

        @jax.jit
        def first(w, s, k):
            _, root = search.evaluate(w, s, tiered_discount=True)
            _, tree = search.initialize(root, k, 1, False)
            return search.grow(w, s, k, tree, 0, 1, 0.995)

        tree = first(weights, state, keys)
        expected = np.array([0.995, 0.998, 1.0])
        np.testing.assert_allclose(
            tree.nodes.discount, np.repeat(expected[:, None], 2, 1)
        )
        np.testing.assert_allclose(
            tree.total[:, 0].sum(1),
            3 + expected * (game.POINTS[np.asarray(ranks)] + 25003) / 2,
            rtol=1e-6,
        )
        with patch.object(root_trial, "endgame", wraps=root_trial.endgame) as call:
            result, _ = jax.jit(
                lambda w, s, k: rollout.policy(
                    w, s, k, 256, 0.995, False, rollout.DISCOUNT_TREE
                )
            )(weights, state, keys)
            self.assertTrue(call.call_args.kwargs["tiered_discount"])
        np.testing.assert_array_equal(result.visits.sum(1), [256, 384, 512])
        self.assertTrue(np.isfinite(result.total).all())
