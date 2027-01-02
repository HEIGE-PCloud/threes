import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from . import game, rollout, solo, solo_eval, v1
from .test_line_gain import tiny


def constant(rows):
    return np.broadcast_to(
        np.array([0.2, 0.1, 0.3, 0.4, 100], "f"), (len(rows), 5)
    ).copy()


def position(rank=12):
    board = np.zeros(16, np.int32)
    board[5] = rank
    return game.State(board, 3, np.array([4, 4, 3]), 21, 21)


class SoloTests(unittest.TestCase):
    def test_transition_parity(self):
        # Exercise every direction and bonus width, including deck/cycle resets.
        rng = np.random.default_rng(932)
        n = 1024
        boards = rng.integers(0, 15, (n, 16), dtype=np.int32)
        boards[: n // 2] %= 7
        boards[n // 2 :, 4] = 14
        counts = rng.integers(0, 5, (n, 3), dtype=np.int32)
        counts[counts.sum(1) == 0] = [1, 0, 0]
        counts[:32] = [0, 0, 1]
        state = game.State(
            boards,
            rng.integers(1, 12, n, dtype=np.int32),
            counts,
            np.resize(np.array([0, 20, 21, 22, 41, 42, 63, 456], dtype=np.int32), n),
            rng.integers(0, 22, n, dtype=np.int32),
        )
        u = rng.random((n, 5), dtype=np.float32)
        u[::5] = 0
        u[1::5] = np.float32(1 - 2**-23)
        actions = np.arange(n, dtype=np.int32) % 4

        def ref(s, a, d):
            legal, _, _ = game.actions(s.board)
            nxt, tag = game.transition(s, a, d)
            return game.observation(s, legal), nxt, tag

        obs, nxt, tags = jax.device_get(jax.jit(jax.vmap(ref))(state, actions, u))
        predicted = np.empty(26, "f")
        after = np.empty(22, "i")
        lib = solo.native()

        def row(states, i):
            return jax.tree.map(lambda x: x[i], states)

        for i in range(n):
            a = actions[i]
            outcome = lib.solo_probe(
                solo.pack(row(state, i)), a, u[i], after, predicted
            )
            np.testing.assert_allclose(predicted, obs[i], atol=1e-7)
            if obs[i, 22 + a] < 0:
                self.assertEqual(outcome, -1)
                continue
            expected = row(nxt, i)
            np.testing.assert_array_equal(after, np.hstack(expected))
            self.assertEqual(outcome, tags[i])

    def test_gain_and_root_coverage(self):
        # A single isolated high tile can slide in all four directions.
        for tiered in (False, True):
            player = solo.Player(constant, 8, tiered)
            for rank, discount in ((12, 0.995), (13, 0.998), (14, 1.0)):
                result = player.choose(position(rank), 12, simulations=4)
                self.assertEqual(result["visits"], [1] * 4)
                self.assertEqual(result["action"], 3)
                self.assertEqual(result["depth"], 1)
                np.testing.assert_allclose(
                    result["q"], 3 + 100 * (discount if tiered else 0.995)
                )

    def test_narrow_and_batched(self):
        for batch in (1, 8, 64):
            p = solo.Player(constant, batch, True)
            a = p.choose(position(), 17, simulations=513)
            b = p.choose(position(), 17, simulations=513)
            self.assertEqual(a["visits"], b["visits"])
            self.assertEqual(a["q"], b["q"])
            self.assertEqual(sum(a["visits"]), 513)
            self.assertGreater(a["depth"], 1)
            self.assertEqual(a["evaluated"] - 1 + a["repeated"] + a["exact"], 513)
            if batch == 1:
                self.assertEqual(a["repeated"], 0)
            else:
                self.assertLess(a["batches"], 257)

    def test_finished_and_forced(self):
        def never(_):
            self.fail("unnecessary inference")

        p = solo.Player(never, 8, True)
        s = position()
        s.board[:] = 1
        with self.assertRaises(ValueError):
            p.choose(s, 3, simulations=99)
        s.board[0:2] = 14
        self.assertEqual(p.choose(s, 3, seconds=1)["action"], 2)
        s.board[:] = 1
        s.board[:4] = 0
        result = p.choose(s, 3, seconds=1)
        self.assertEqual((result["action"], result["simulations"]), (0, 0))
        with self.assertRaises(ValueError):
            p.choose(s, 3, seconds=0)
        with self.assertRaises(ValueError):
            p.choose(s, 3, seconds=1, simulations=100)

    def test_deadline_and_invalid_model(self):
        t = [0.0]

        def slow(x):
            t[0] += 0.04
            return constant(x)

        p = solo.Player(slow, 16, True)
        with patch.object(solo.time, "perf_counter", side_effect=lambda: t[0]):
            r = p.choose(position(), 0, seconds=1)
        self.assertGreaterEqual(r["seconds"], 0.95)
        self.assertLessEqual(r["seconds"], 1.00001)
        self.assertGreater(r["simulations"], 4)
        p = solo.Player(lambda x: constant(x) * np.nan, 8, True)
        with self.assertRaises(FloatingPointError):
            p.choose(position(), 1, simulations=20)

    def test_deal_isolation_and_model(self):
        seed = np.uint32(851)
        stream = rollout.start(seed, 1)
        s = solo_eval.opening(seed)
        player = solo.Player.from_model(tiny(), 8, True)
        decision = solo_eval.decide(player, s, seed, {"simulations": 31})
        action = decision["action"]

        def frozen(weights, states, keys, simulations):
            from . import search

            legal = game.actions(states.board[0])[0]
            x = game.observation(s, legal)[None, :]
            return search.Result(
                x,
                jax.nn.one_hot(jnp.array([action]), 4),
                jnp.array([action]),
                None,
                None,
            )

        env, event = rollout.advance(
            stream, None, 0, 0.995, False, refill=False, frozen_search=frozen
        )
        after, obs, _win, score, done = solo_eval.advance(s, seed, np.int32(action))
        for a, b in zip(after, env.states, strict=True):
            np.testing.assert_array_equal(a, b[0])
        np.testing.assert_allclose(obs, event.rows[0, :26], atol=1e-7)
        self.assertEqual(score, event.points[0])
        self.assertEqual(done, event.done[0])

    def test_reference_and_profile(self):
        # Use a tiny gain model and a small visit count, without GPU timing.
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(tmp)
            solo_eval.profile(tiny(), True, [4, 8], out, {"simulations": 8})
            base = v1.read(out / "reference.json")
            runs = v1.read(out / "profile.json")
            self.assertEqual(len(runs), 2)
            self.assertEqual(base["simulations"], 8)
            for run in runs:
                self.assertEqual(len(run["moves"]), len(base["moves"]))
                self.assertTrue(all(sum(m["visits"]) == 8 for m in run["moves"]))
                self.assertGreater(run["median_speedup"], 0)

    def test_resume_after_partial_move(self):
        cfg = {"seed": 91237, "games": 2, "budget": {"simulations": 5}}
        p = solo.Player(constant, 4, True)
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(tmp)
            report = solo_eval.evaluate(p, out, cfg)
            self.assertTrue(report["complete"])
            self.assertEqual(report["games"], 2)
            self.assertEqual(report["timing"]["decisions"], report["positions"])
            trace = out / "deal-91238.jsonl"
            records = solo_eval.recover(trace)
            lines = trace.read_bytes().splitlines(keepends=True)
            trace.write_bytes(b"".join(lines[:-1]) + lines[-1][:20])
            again = solo_eval.evaluate(p, out, cfg)
            self.assertEqual(report["csv_sha256"], again["csv_sha256"])
            self.assertEqual(solo_eval.recover(trace)[:-1], records[:-1])
            self.assertEqual(v1.read(out / "live.json")["phase"], "Complete")
            with self.assertRaises(ValueError):
                solo_eval.evaluate(p, out, cfg | {"games": 3})
            trace.write_bytes(trace.read_bytes().replace(b'"turn":1,', b'"turn":3,', 1))
            with self.assertRaises(ValueError):
                solo_eval.evaluate(p, out, cfg)
