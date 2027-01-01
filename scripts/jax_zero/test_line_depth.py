import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from . import learn, line_model, v1
from . import line_depth as study
from .test_line_model import examples


class DepthTest(unittest.TestCase):
    def test_budget_and_independent_layers(self):
        base = study.initialize(6, 11)
        for depth, expected in [
            (6, 1004994),
            (9, 1004034),
            (12, 998274),
            (18, 1001154),
        ]:
            w = study.initialize(depth, 11)
            self.assertEqual(study.count(w), expected)
            self.assertEqual(len(w["blocks"]), depth)
            self.assertEqual(
                len({np.asarray(b["read"][0]).tobytes() for b in w["blocks"]}), depth
            )
            for key in w.keys() - {"blocks"}:
                for x, y in zip(
                    jax.tree.leaves(w[key]), jax.tree.leaves(base[key]), strict=True
                ):
                    np.testing.assert_array_equal(x, y)
        with self.assertRaises(ValueError):
            study.count({**base, "extra": np.array([0.0])})

    def test_shapes_and_equivariance(self):
        perms = learn.permutations()
        x = examples()[:2, perms].reshape(-1, 34)
        for d in study.WIDTHS:
            w = line_model.mixed(study.initialize(d, 22))
            logits, v = line_model.forward(w, x)
            np.testing.assert_array_equal(v, 0)
            np.testing.assert_array_equal(logits == -1e6, x[:, 22:26] < 0)
            y = np.asarray(logits).reshape(2, 8, 4)
            np.testing.assert_allclose(y, y[:, 0, perms[:, 22:26] - 22], atol=2e-6)

    def test_old_default_preserved(self):
        for x, y in zip(
            jax.tree.leaves(line_model.initialize(1)),
            jax.tree.leaves(line_model.initialize(1, cell_hidden=128)),
            strict=True,
        ):
            np.testing.assert_array_equal(x, y)

    def test_teacher_selection(self):
        cfg = {
            "labels": {},
            "simulations": 0,
            "seeds": list(study.SEEDS),
            "games": 4,
            "deal": study.transfer.DEAL,
        }
        r = {"settings": cfg, "complete": True, "results": {}, "summary": {"6000": {}}}
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study.transfer, "GAMES", 4),
        ):
            folder = Path(d)
            for method, score in {"baseline": 25, "scaled": 40, "halving": 32}.items():
                r["summary"]["6000"]["base-" + method] = {"mean_score": score}
                for seed in study.SEEDS:
                    k = study.analysis.tag("base", method, seed, 6000)
                    p = folder / f"{k}.npy"
                    np.save(
                        p,
                        np.stack(
                            [
                                np.arange(4) + cfg["deal"],
                                np.ones(4),
                                np.full(4, score),
                                np.full(4, 10),
                            ],
                            1,
                        ),
                    )
                    r["results"][k] = {
                        "games": {"sha256": v1.digest(p), "mean_score": score}
                    }
            r["results"].update({str(i): {} for i in range(64)})
            self.assertEqual(study.select(r, {}, folder)[0], "scaled")
            with self.assertRaises(ValueError):
                study.select(r | {"complete": False}, {}, folder)
            p.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                study.select(r, {}, folder)

    def test_paired_across_seeds(self):
        r = {"results": {}}
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study.transfer, "GAMES", 6),
        ):
            for depth in study.WIDTHS:
                for seed in study.SEEDS:
                    k = study.key(depth, seed, study.END)
                    p = Path(d) / f"{k}.npy"
                    np.save(
                        p,
                        np.stack(
                            [
                                np.arange(6) + study.DEAL,
                                np.full(6, 500),
                                np.arange(6) + depth,
                                np.full(6, 9),
                            ],
                            1,
                        ),
                    )
                    r["results"][k] = {
                        "games": {"sha256": v1.digest(p)},
                        "held": {"kl": 0.1},
                        "inference_ms": 1.2,
                    }
            out = study.summarize(r, Path(d))
            self.assertEqual(out["12000"], {})
            self.assertEqual(out["24000"]["18"]["score_family_95"], [12, 12])
            self.assertEqual(
                out["24000"]["9"]["vs_6"]["score_delta_per_seed"], [3, 3, 3]
            )
