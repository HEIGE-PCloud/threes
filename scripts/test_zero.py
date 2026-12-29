# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Check model stability, augmentation, checkpoint metadata and the Rust bridge."""

import tempfile
import unittest
from pathlib import Path

import compare_selfplay
import mlx.core as mx
import numpy as np
import selfplay
import survival
import zero


class ZeroTests(unittest.TestCase):
    def test_paired_score_comparison(self):
        a = {b"a": 10, b"b": 30, b"c": 20}
        b = {b"c": 25, b"a": 15, b"b": 35}
        summary = compare_selfplay.paired(a, b)
        self.assertEqual(summary["higher"], 3)
        self.assertEqual(summary["mean_delta_ci95"], [5.0, 5.0])
        with self.assertRaises(ValueError):
            compare_selfplay.paired(a, {b"other": 30})

    def test_scores_by_deal_rejects_duplicate_openings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.bin"
            rows = np.zeros((3, 34), dtype="<f4")
            rows[:, 31] = [2, 1, 1]
            rows[:, 32] = [30, 30, 90]
            path.write_bytes(zero.SCORE_HEADER + rows.tobytes())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                compare_selfplay.scores_by_deal(path, 2)
            rows[2, 16] = 1
            path.write_bytes(zero.SCORE_HEADER + rows.tobytes())
            scores = compare_selfplay.scores_by_deal(path, 2)
            self.assertEqual(sorted(scores.values()), [30, 90])

    def test_search_schedule_preserves_existing_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = {"simulations": 32, "seed": 7}
            selfplay.write(root / "settings.json", settings)
            (root / "gen-0024").mkdir()
            (root / "gen-0024" / "self.bin").touch()
            with self.assertRaises(ValueError):
                selfplay.resume_settings(root, {**settings, "increase_at": [24, 256]})
            change = {**settings, "increase_at": [25, 256]}
            selfplay.resume_settings(root, change)
            selfplay.resume_settings(root, change)
            with self.assertRaises(ValueError):
                selfplay.resume_settings(root, settings)
            with self.assertRaises(ValueError):
                selfplay.resume_settings(root, {**change, "seed": 0})
            self.assertEqual(selfplay.search_budget(32, [25, 256], 24), 32)
            self.assertEqual(selfplay.search_budget(32, [25, 256], 25), 256)
            self.assertEqual(selfplay.search_budget(32, [25, 256], 128), 256)

    def test_update_schedule_reuses_games_but_protects_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = {"steps": 1200, "increase_at": [25, 256]}
            selfplay.write(root / "settings.json", base)
            folder = root / "gen-0028"
            folder.mkdir()
            (folder / "self.bin").touch()
            schedule = {**base, "steps_at": [28, 12000]}
            (folder / "model.npz").touch()
            with self.assertRaises(ValueError):
                selfplay.resume_settings(root, schedule)
            (folder / "model.npz").unlink()
            selfplay.resume_settings(root, schedule)
            selfplay.resume_settings(root, schedule)
            self.assertEqual(selfplay.update_budget(schedule, 27), 1200)
            self.assertEqual(selfplay.update_budget(schedule, 28), 12000)
            self.assertEqual(selfplay.update_budget(schedule, 128), 12000)
            with self.assertRaises(ValueError):
                selfplay.resume_settings(root, base)

    def test_inference_batch_rounding(self):
        for n in range(1, 2049):
            size = zero.inference_size(n, True)
            self.assertEqual(
                zero.inference_size(n, False), 1 << max(5, (n - 1).bit_length())
            )
            self.assertGreaterEqual(size, n)
            self.assertLess(size - n, 128)
            self.assertEqual(size % 32, 0)

    def test_transforms_map_swipes_and_tiles_together(self):
        perms = zero.symmetries()
        self.assertEqual(len(np.unique(perms, axis=0)), 8)
        for p in perms:
            np.testing.assert_array_equal(p[22:26] - 22, p[26:30] - 26)
            np.testing.assert_array_equal(p[16:22], np.arange(16, 22))
            for dst, src in enumerate(p[22:26] - 22):
                step = [-4, 4, -1, 1]
                self.assertEqual(p[5 + step[dst]] - p[5], step[src])

    def test_pipeline_preserves_games(self):
        # A deterministic evaluator makes this sensitive to swapped replies,
        # noise/RNG ordering and extra or missing simulations, not GPU rounding.
        import subprocess

        def run(folder, pipelined, games, batch, sims, flags):
            path = folder / ("pipeline" if pipelined else "sync")
            cmd = [
                "target/release/zero_search",
                str(path),
                "--seed",
                "511",
                "--games",
                str(games),
                "--batch",
                str(batch),
                "--simulations",
                str(sims),
                *flags,
            ]
            if pipelined:
                cmd.append("--pipeline")
            sizes = []
            pending = None
            with subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ) as rust:
                while True:
                    header = rust.stdout.read(4)
                    self.assertEqual(len(header), 4)
                    n = int.from_bytes(header, "little")
                    if n == 0:
                        self.assertIsNone(pending)
                        break
                    deferred = bool(n & zero.DEFER)
                    n &= ~zero.DEFER
                    if not n:
                        self.assertIsNotNone(pending)
                        rust.stdin.write(pending)
                        rust.stdin.flush()
                        pending = None
                        continue
                    self.assertLessEqual(n, batch)
                    sizes.append(n)
                    x = np.frombuffer(rust.stdout.read(n * 104), "<f4").reshape(n, 26)
                    reply = np.empty((n, 5), dtype="<f4")
                    reply[:, :4] = (x[:, :4] + 1) / 16
                    reply[:, 4] = x[:, 4:16].sum(1) / (1 if "--score" in flags else 256)
                    data = reply.tobytes()
                    if deferred:
                        data, pending = pending, data
                    if data is not None:
                        rust.stdin.write(data)
                        rust.stdin.flush()
                self.assertEqual(rust.wait(), 0)
            rows = zero.read(path, score="--score" in flags)
            ends = np.flatnonzero(rows[:, 31] == 1) + 1
            self.assertEqual(len(ends), games)
            episodes = sorted(r.tobytes() for r in np.split(rows, ends[:-1]))
            return episodes, sum(sizes), sizes[0]

        for games, batch, sims, flags in [
            (1, 1, 0, ["--score"]),
            (19, 7, 5, ["--score", "--explore", "--final-score"]),
            (11, 4, 8, ["--practice", "3", "--explore"]),
            (1109, 1057, 4, ["--score", "--explore"]),
        ]:
            with self.subTest(games=games), tempfile.TemporaryDirectory() as tmp:
                a = run(Path(tmp), False, games, batch, sims, flags)
                b = run(Path(tmp), True, games, batch, sims, flags)
                self.assertEqual(a[1], b[1])
                self.assertTrue(a[0] == b[0])
                if batch > 1024:
                    self.assertLess(b[2], a[2])

    def test_pipeline_with_mlx(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = zero.initialize(11, width=32, blocks=1, score=True)
            report = zero.play(
                model,
                Path(tmp) / "async.bin",
                180,
                1050,
                4,
                1024,
                explore=True,
                pipeline=True,
            )
            self.assertTrue(report["pipeline"])
            self.assertEqual(report["games"], 1050)
            self.assertGreater(report["deferred_batches"], 0)
            self.assertEqual(report["root_coverage"], 1.0)

    def test_mask_and_scale(self):
        x = np.zeros((3, 26), np.float32)
        x[:, 22:] = [[0, -10, -1000, -1000], [-1000, 0, -1000, -1000], [0, 0, 0, 0]]
        prior = zero.prior_logits(mx.array(x), mx.array(True))
        np.testing.assert_allclose(np.asarray(prior)[0], [1, -1, -1000, -1000])
        model = zero.initialize(0, width=32, blocks=1, normalize=True)
        y = np.asarray(zero.predict(model.weights, mx.array(x), mx.array(True)))
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_allclose(y[:, :4].sum(1), 1, rtol=1e-5)
        np.testing.assert_array_equal(y[1, :4], [0, 1, 0, 0])
        self.assertTrue(((y[:, 4] >= 0) & (y[:, 4] <= 1)).all())

    def test_residual_add_stays_in_full_precision(self):
        # Each term is representable in fp16 but their sum is not.
        model = zero.initialize(7, width=32, blocks=1)
        w = model.weights
        w[1] = mx.full((32,), 50000.0)
        w[5] = mx.arange(32).astype(mx.float32) * 1000.0
        output = zero.predict(w, mx.zeros((8, 26)), mx.array(False))
        self.assertTrue(np.isfinite(np.asarray(output)).all())

    def test_score_distribution_preserves_points(self):
        points = np.array(
            [0, 0.25, 3, 9, 420.5, 500000, 1594323, zero.SUPPORT[-1]], "f"
        )
        dist = np.asarray(zero.score_targets(mx.array(points)))
        np.testing.assert_allclose(dist.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(dist @ zero.SUPPORT, points, atol=1e-5, rtol=1e-6)
        self.assertTrue((dist >= 0).all())
        self.assertTrue(((dist > 0).sum(1) <= 2).all())
        for perm in zero.symmetries(34):
            np.testing.assert_array_equal(perm[30:], np.arange(30, 34))

    def test_score_model_uses_only_the_mask(self):
        model = zero.initialize(13, width=32, blocks=1, score=True)
        x = np.zeros((2, 26), "f")
        x[0, 22:] = [0, -10, -1000, -6]
        x[1, 22:] = [-5, 0, -1000, 0]
        y = np.asarray(zero.predict(model.weights, mx.array(x), mx.array(False)))
        np.testing.assert_allclose(y[0], y[1])
        self.assertEqual(y[0, 2], 0.0)
        self.assertGreater(y[0, 4], 1.0)

    def test_final_score_checkpoint_uses_the_terminal_distribution(self):
        model = zero.initialize(2, width=32, blocks=1, score=True)
        model.final_score = True
        model.weights[-2] = mx.zeros_like(model.weights[-2])
        bias = np.full(zero.SCORE_OUTPUTS, -100.0, dtype="f")
        bias[12 + 2] = bias[12 + len(zero.SUPPORT) + 10] = 0.0
        model.weights[-1] = mx.array(bias)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "final.npz"
            zero.save(model, path)
            restored = zero.load(path)
            self.assertTrue(restored.final_score)
            for use_final, index in [(False, 2), (True, 10)]:
                y = zero.predict(
                    restored.weights, mx.zeros((2, 26)), mx.array(False), use_final
                )
                self.assertEqual(y[0, 4].item(), zero.SUPPORT[index])

    def test_discount_checkpoint_and_relabel(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = zero.initialize(1, width=32, blocks=1, score=True)
            model.discount = 0.95
            path = Path(tmp) / "model.npz"
            zero.save(model, path)
            model = zero.load(path)
            self.assertEqual(model.discount, 0.95)
            data = path.with_suffix(".bin")
            report = zero.play(model, data, 500, 7, 4, 5, explore=True, pipeline=True)
            self.assertEqual(report["discount"], 0.95)
            rows = zero.read(data, score=True)
            np.testing.assert_array_equal(zero.relabel(rows, 0.95), rows)
            undiscounted = zero.relabel(rows, 1.0)
            np.testing.assert_array_equal(undiscounted[:, :33], rows[:, :33])
            scores = np.array([0, 0, 0] + [3 ** (r - 2) for r in range(3, 16)])[
                rows[:, :16].astype(int)
            ].sum(1)
            np.testing.assert_array_equal(undiscounted[:, 33], rows[:, 32] - scores)
            self.assertTrue((undiscounted[:, 33] > rows[:, 33]).any())
            for bad in (-0.1, 1.1, float("nan")):
                with self.assertRaises(ValueError):
                    zero.discount_factor(bad)

    def test_fatal_swipe_transforms_with_board(self):
        # Two adjacent sixes on a full board, next card 2. Merging left
        # leaves no pair. Merging right creates a 2 above a 1.
        row = np.zeros(34, dtype="f")
        row[:16] = [1, 4, 5, 2, 3, 5, 7, 5, 4, 4, 8, 9, 6, 1, 1, 3]
        row[16] = 1
        row[31] = 4
        order = zero.symmetries(34)
        rows = row[order]
        selected, fatal = survival.survival_cases(rows)
        self.assertEqual(len(selected), 8)
        np.testing.assert_array_equal(fatal, (order[:, 26:30] == 28).argmax(1))
        win = row.copy()
        win[8:10] = 14
        win[30:32] = [15, 1]
        self.assertEqual(len(survival.survival_cases(win[None, :])[0]), 0)
        rows[0, 16] = 4
        rows[1, 0] = 0
        self.assertEqual(len(survival.survival_cases(rows)[0]), 6)

    def test_cnn_distillation_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            student = zero.initialize_cnn(123)
            teacher = zero.initialize(12, width=32, blocks=1, score=True)
            self.assertEqual(teacher.architecture, "mlp")
            self.assertEqual(student.architecture, "cnn")
            self.assertEqual(sum(p.size for p in student.weights), 67078)
            teacher_before = [np.asarray(p).copy() for p in teacher.weights]
            replay = directory / "teacher.bin"
            zero.play(teacher, replay, 123, 4, 4, 4, explore=True)
            sources = [(replay, 1.0)]
            trained = zero.fit(
                student, sources, 3, 90, 0.0004, batch=64, teacher=teacher
            )
            self.assertFalse(
                np.array_equal(
                    np.asarray(trained.weights[0]), np.asarray(student.weights[0])
                )
            )
            for old, new in zip(teacher_before, teacher.weights):
                np.testing.assert_array_equal(old, np.asarray(new))
            path = directory / "student.npz"
            zero.save(trained, path)
            loaded = zero.load(path)
            self.assertEqual(loaded.architecture, "cnn")
            rows = zero.read(replay, True)[:16]
            y = np.asarray(
                zero.predict(loaded.weights, mx.array(rows[:, :26]), mx.array(False))
            )
            np.testing.assert_allclose(y[:, :4].sum(1), 1.0, atol=1e-6)
            self.assertTrue((y[:, :4][rows[:, 22:26] == -1000] == 0).all())
            self.assertTrue(np.isfinite(y).all())
            own = directory / "student.bin"
            zero.play(loaded, own, 1000, 4, 4, 4, pipeline=True)
            updated = zero.fit(loaded, [(own, 1.0)], 2, 91, 0.0004, batch=64)
            self.assertFalse(
                np.array_equal(
                    np.asarray(updated.weights[0]), np.asarray(loaded.weights[0])
                )
            )
            teacher.discount = 0.95
            with self.assertRaises(ValueError):
                zero.fit(student, sources, 1, 90, 0.0004, batch=64, teacher=teacher)

    def test_score_replay_from_real_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = zero.initialize(0, width=32, blocks=1, score=True)
            path = Path(tmp) / "score.bin"
            report = zero.play(model, path, 420, 4, 6, 4, explore=True)
            rows = zero.read(path, score=True)
            with self.assertRaises(ValueError):
                zero.read(path)
            self.assertEqual(report["root_coverage"], 1.0)
            self.assertTrue(np.isin(rows[:, 22:26], [-1000, 0]).all())
            np.testing.assert_allclose(rows[:, 26:30].sum(1), 1, atol=1e-6)
            # Recompute gains from board ranks, including the terminal spawn.
            scores = np.array([0, 0, 0] + [3 ** (r - 2) for r in range(3, 16)])[
                rows[:, :16].astype(int)
            ].sum(1)
            last = rows[:, 31] == 1
            next_score = np.where(last, rows[:, 32], np.roll(scores, -1))
            gain = (
                next_score - scores + 0.98 * np.where(last, 0, np.roll(rows[:, 33], -1))
            )
            np.testing.assert_allclose(gain, rows[:, 33], rtol=1e-5)
            updated = zero.fit(model, [(path, 1.0)], 3, 42, 0.0004, batch=64)
            checkpoint = Path(tmp) / "score.npz"
            zero.save(updated, checkpoint)
            restored = zero.load(checkpoint)
            self.assertTrue(restored.score)
            for sl in [slice(0, 4), slice(4, 12), slice(12, 37), slice(37, None)]:
                self.assertFalse(
                    np.array_equal(
                        np.asarray(restored.weights[-1])[sl],
                        np.asarray(model.weights[-1])[sl],
                    )
                )

    def test_search_train_save_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model = zero.initialize(12, width=32, blocks=1, normalize=True)
            path = directory / "games.bin"
            report = zero.play(model, path, 420, 8, 4, 4, practice=2, explore=True)
            self.assertEqual(report["games"], 8)
            rows = zero.read(path)
            np.testing.assert_allclose(rows[:, 26:30].sum(1), 1)
            self.assertTrue((rows[:, 26:30][rows[:, 22:26] == -1000] == 0).all())
            trained = zero.fit(model, [(path, 1.0)], 2, 51, 0.0005, batch=32)
            checkpoint = directory / "model.npz"
            zero.save(trained, checkpoint)
            restored = zero.load(checkpoint)
            self.assertTrue(restored.normalize)
            self.assertFalse(
                np.array_equal(
                    np.asarray(model.weights[0]), np.asarray(restored.weights[0])
                )
            )
            for a, b in zip(trained.weights, restored.weights):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


if __name__ == "__main__":
    unittest.main()
