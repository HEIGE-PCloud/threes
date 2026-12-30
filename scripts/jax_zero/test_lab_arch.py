import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import attention, lab_arch, network, v1_eval
from .test_line_model import examples


class LabArchitectureTest(unittest.TestCase):
    def test_final_checkpoint_just_inside_budget(self):
        self.assertTrue(lab_arch.reaches_budget(28.7, 29.2, True))
        self.assertFalse(lab_arch.reaches_budget(28.7, 29.2, False))
        self.assertFalse(lab_arch.reaches_budget(23, 29.2, True))
        self.assertTrue(lab_arch.reaches_budget(30, 29.2, False))

    def test_scratch_models(self):
        rows = jnp.array(examples()[:2, :26])
        for name in lab_arch.MODELS:
            with self.subTest(name=name):
                w = attention.initialize(
                    7, v1_eval.NAME if name == "standard" else name
                )
                self.assertLess(
                    abs(sum(v.size for v in jax.tree.leaves(w)) / 268126 - 1), 0.02
                )
                logits, aux = network.forward(attention.mixed(w), rows)
                self.assertEqual(logits.shape, (2, 4))
                self.assertEqual(aux.shape, (2, 58))
                self.assertTrue(np.isfinite(aux).all())
                self.assertEqual(logits[1, 1], -1e6)
                if name == "lines":
                    continue
                b = w["blocks"][0]
                self.assertEqual(len(b["ln"]) == 1, name in ("rms", "both"))
                self.assertEqual(
                    b["up"][0].shape[1] > b["down"][0].shape[0],
                    name in ("gated", "both"),
                )
