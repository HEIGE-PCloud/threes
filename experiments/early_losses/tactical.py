"""Evaluate each in-memory replay treatment on the same fixed roots."""

import jax
import numpy as np
from branches import load
from roots import analyze, states


class Tactical:
    def __init__(self):
        p = load()
        self.state = states(p["rows"], p["turn"])
        self.ids = p["ids"]
        self.r = p["risk4"]
        self.best = np.where(self.r < 0, 2, self.r).min(1)
        self.base = np.load("root256.npz")["action"]
        self.orig = p["action"]

    def test(self, weights):
        acts = []
        n = len(self.ids)
        for j in range(0, n, 1024):
            ix = np.minimum(np.arange(1024) + j, n - 1)
            s = jax.tree.map(lambda a, ix=ix: a[ix], self.state)
            acts.append(np.asarray(analyze(weights, s, self.ids[ix], 256)[0]))
        a = np.concatenate(acts)[:n]

        def risk(actions):
            return self.r[np.arange(n), actions] - self.best >= 0.10 - 1e-8

        bad = risk(a)
        base = risk(self.base)
        return [
            sum(a != self.base),
            sum(bad),
            sum(base & ~bad),
            sum(~base & bad),
            sum(bad & risk(self.orig)),
        ]
