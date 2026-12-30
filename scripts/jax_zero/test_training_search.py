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
        for cap, mean in [(2, 320), (3, 384), (4, 448)]:
            plan = ts.Plan("drift", direct=cap)
            cfg = plan.settings(8192, 256)
            self.assertEqual(cfg["budgets"], [256, 256 * cap])
            self.assertEqual(cfg["lanes"], [6144, 2048])
            self.assertEqual(cfg["simulations"], mean)
            self.assertEqual(ts.Plan.from_settings(cfg, 8192, 256), plan)
        with self.assertRaises(ValueError):
            ts.Plan("margin", direct=1)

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
            (ts.Plan("learned", coef, direct=3), True),
            (ts.Plan("policy", direct=3), True),
            (ts.Plan("drift", direct=3), True),
        ]:
            budgets = plan.settings(32, 8)["budgets"]

            def run(s, k, plan=plan, noise=noise, budgets=budgets):
                return (
                    rollout.policy(None, s, k, 8, 0.995, noise, plan),
                    budget_search.snapshots(None, s, k, budgets, explore=noise),
                )

            (result, mask), refs = jax.jit(run)(states, keys)
            counts = np.asarray(result.visits.sum(1))
            np.testing.assert_array_equal(
                np.unique(counts, return_counts=True)[1], plan.settings(32, 8)["lanes"]
            )
            np.testing.assert_array_equal(mask, counts == budgets[-1])
            self.assertEqual(counts[0], 8)
            for n, ref in zip(budgets, refs, strict=True):
                for a, b in zip(result, ref, strict=True):
                    np.testing.assert_allclose(
                        a[counts == n], b[counts == n], rtol=1e-6
                    )
            # The 3x budget has a non-binary divisor. Allow the final FP32
            # sum to round by one unit while checking the visit labels.
            np.testing.assert_allclose(
                result.policy.sum(1), 1, rtol=np.finfo(np.float32).eps
            )
            np.testing.assert_array_equal(
                np.rint(np.asarray(result.policy) * counts[:, None]), result.visits
            )

    def test_policy_uses_clean_confidence_and_skips_forced_moves(self):
        keys = random.split(random.key(83), 3)
        visits = jnp.array([[256, 0, 0, 0], [128, 128, 0, 0], [225, 31, 0, 0]])
        now = search.Result(None, visits / 256, jnp.zeros(3, "i"), visits, None)
        prior = jnp.array([[0.5, 0.5, 0, 0], [0.9, 0.1, 0, 0], [0.51, 0.49, 0, 0]])
        ids = ts.select(None, now, None, keys, 1, "policy", prior=prior)
        np.testing.assert_array_equal(ids, [2])
        np.testing.assert_array_equal(
            ts.select(None, now, None, keys, 1, "margin"), [1]
        )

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
