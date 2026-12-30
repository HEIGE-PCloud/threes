import json
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from . import budget_search, game, rollout, search, v1
from . import training_search as ts
from .test_budget_search import predict


class TrainingSearchTest(unittest.TestCase):
    def test_schedule(self):
        p = ts.Plan()
        self.assertEqual(
            v1.self_play_settings("baseline", p)["lanes"], [6144, 1024, 1024]
        )
        self.assertEqual(p.settings(8192, 256)["simulations"], 512)
        self.assertEqual(
            ts.Plan(deep_divisor=32).settings(8192, 256)["simulations"], 368
        )
        self.assertEqual(
            json.loads(json.dumps(p.settings(8192, 256))), p.settings(8192, 256)
        )
        with self.assertRaises(ValueError):
            ts.Plan("learned")
        with self.assertRaises(ValueError):
            ts.Plan("unknown")

    @patch.object(search.network, "predict", predict)
    def test_continue_exactly(self):
        keys = random.split(random.key(52), 32)
        states = jax.vmap(game.opening)(keys)
        states = states._replace(
            board=states.board.at[0].set(jnp.array([14, 14] + [0] * 14))
        )
        coef = tuple(float(i) for i in range(len(ts.FEATURES)))
        for plan, noise in [
            (ts.Plan(), False),
            (ts.Plan("learned", coef, coef, 32), True),
        ]:

            def run(s, k, plan=plan, noise=noise):
                return (
                    rollout.policy(None, s, k, 8, 0.995, noise, plan),
                    budget_search.snapshots(None, s, k, (8, 16, 64), explore=noise),
                )

            (result, mask), refs = jax.jit(run)(states, keys)
            counts = np.asarray(result.visits.sum(1))
            np.testing.assert_array_equal(
                np.unique(counts, return_counts=True)[1], plan.settings(32, 8)["lanes"]
            )
            np.testing.assert_array_equal(mask, counts == 64)
            self.assertEqual(counts[0], 8)
            for n, ref in zip((8, 16, 64), refs, strict=True):
                for a, b in zip(result, ref, strict=True):
                    np.testing.assert_allclose(
                        a[counts == n], b[counts == n], rtol=1e-6
                    )
            np.testing.assert_allclose(result.policy.sum(1), 1)

    @patch.object(search.network, "predict", predict)
    def test_only_compacted_prefixes_grow(self):
        keys = random.split(random.key(63), 32)
        states = jax.vmap(game.opening)(keys)
        with patch.object(search, "grow", wraps=search.grow) as grow:
            jax.eval_shape(
                lambda s: rollout.policy(
                    None, s, keys, 256, 0.995, True, ts.Plan("drift")
                ),
                states,
            )
            calls = grow.call_args_list
            self.assertEqual([len(c.args[2]) for c in calls], [32, 8, 4])
            self.assertEqual(
                [c.args[4:6] for c in calls[1:]], [(256, 512), (512, 2048)]
            )
