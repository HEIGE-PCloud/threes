"""Low-latency Swipe-Line V9 search on one public position at a time."""

import ctypes as ct
import math
import os
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import game, line_actor, line_benchmark, network, search, v1


@lru_cache(maxsize=1)
def native():
    """Build once per process. No toolchain or artifacts in the training path."""
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "solo.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("solo_tree.cpp")),
                "-o",
                str(dst),
            ],
            check=True,
        )
        lib = ct.CDLL(str(dst))
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS,ALIGNED")
    floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS,ALIGNED")
    ptr = ct.c_void_p
    lib.solo_new.argtypes = [ints, ct.c_uint64, ints, floats, ct.c_float]
    lib.solo_new.restype = ptr
    lib.solo_delete.argtypes = [ptr]
    lib.solo_delete.restype = None
    lib.solo_request.argtypes = [ptr, ct.c_int, floats]
    lib.solo_resolve.argtypes = [ptr, floats]
    lib.solo_result.argtypes = [ptr, ints, floats]
    lib.solo_probe.argtypes = [ints, ct.c_int, floats, ints, floats]
    return lib


def pack(state):
    x = np.concatenate([np.atleast_1d(a) for a in state]).astype(np.int32)
    if (
        x.shape != (22,)
        or x[:16].min() < 0
        or x[:16].max() >= 15
        or not 1 <= x[16] <= 11
        or x[17:20].min() < 0
        or x[17:20].max() > 4
        or x[17:20].sum() == 0
        or not 0 <= x[20] <= 100000
        or not 0 <= x[21] <= 21
    ):
        raise ValueError("invalid or finished public position")
    return x


@jax.jit
def predict(weights, rows):
    prior, gain = network.predict(weights, rows)
    return jnp.concatenate((prior, gain[:, None]), axis=1)


def load(root, generation):
    settings = v1.read(root / "settings.json")
    if settings["architecture"] != "swipe-line-v9" or generation < 13:
        raise ValueError("expected a V9 checkpoint after the V8 fork")
    schedule = settings.get("discount_schedule")
    if schedule and schedule != dict(
        after_generation=schedule["after_generation"], **game.discount_settings()
    ):
        raise ValueError("unexpected discount configuration")
    tiered = bool(schedule and generation > schedule["after_generation"])
    folder = v1.folder(root, generation)
    if tiered != bool(v1.read(folder / "metrics.json").get("discount_schedule")):
        raise ValueError("checkpoint and run disagree about the discount")
    w = line_benchmark.load_actor(root, generation, settings)
    return line_actor.model(w, settings["actor"]["passes"]), tiered


class Player:
    """One shared tree. Batch size counts leaves, never other deals."""

    def __init__(self, evaluate, batch, tiered):
        if type(batch) is not int or not 1 <= batch <= 4096:
            raise ValueError("invalid leaf batch size")
        self.lib = native()
        self.batch = batch
        self.rows = np.zeros((batch, 26), np.float32)
        self.evaluate = evaluate
        self.discounts = np.full(16, game.GAIN_DISCOUNT, np.float32)
        if tiered:
            for rank, value in game.GAIN_TIERS:
                self.discounts[rank:] = value

    @classmethod
    def from_model(cls, weights, batch, tiered):
        if not network.discounted_gain(weights):
            raise ValueError("expected a gain model")
        # Static buffer and one transfer in each direction. Warm up before
        # starting the move clock, including the shape used for the root.
        player = cls(lambda x: np.asarray(predict(weights, x)), batch, tiered)
        player.evaluate(player.rows)
        return player

    def choose(self, state, seed, *, seconds=None, simulations=None):
        if (seconds is None) == (simulations is None):
            raise ValueError("provide one search budget")
        if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("expected a positive finite time")
        if simulations is not None and (
            type(simulations) is not int or not 1 <= simulations <= 1_000_000
        ):
            raise ValueError("invalid simulation count")
        begin = time.perf_counter()
        limit = simulations or 1_000_000
        lib = self.lib
        tree = lib.solo_new(pack(state), seed, game.POINTS, self.discounts, search.PUCT)
        visits = batches = evaluated = 0
        elapsed_nn = longest = 0.0
        stats = np.zeros(7, np.int32)
        values = np.zeros(4, np.float32)
        try:
            while visits < limit:
                start = time.perf_counter()
                # Soft deadline. Finish at least the first coverage pass and
                # leave room for one more batch only if it is likely to fit.
                if seconds and visits >= 4 and start - begin + longest >= seconds:
                    break
                count = lib.solo_request(
                    tree, min(self.batch, limit - visits), self.rows
                )
                if count < 0:
                    raise ValueError("terminal board or pending inference")
                if count:
                    t = time.perf_counter()
                    pred = np.require(
                        self.evaluate(self.rows),
                        dtype=np.float32,
                        requirements=["C", "A"],
                    )
                    elapsed_nn += time.perf_counter() - t
                    if pred.shape != (self.batch, 5):
                        raise ValueError("wrong prediction shape")
                    batches += 1
                    evaluated += count
                elif not batches:
                    # Immediate win or only one legal swipe.
                    break
                # An all-terminal batch performs all its backups in native code.
                visits = lib.solo_resolve(tree, pred)
                if visits < 0:
                    raise FloatingPointError("invalid policy or value")
                longest = max(longest * 0.95, time.perf_counter() - start)
            action = lib.solo_result(tree, stats, values)
            if (
                action < 0
                or int(stats[:4].sum()) != visits
                or visits != evaluated - int(batches > 0) + stats[4] + stats[5]
            ):
                raise RuntimeError("incomplete tree")
        finally:
            lib.solo_delete(tree)
        return {
            "action": action,
            "visits": stats[:4].tolist(),
            "q": values.tolist(),
            "simulations": visits,
            "evaluated": evaluated,
            "batches": batches,
            "repeated": int(stats[4]),
            "exact": int(stats[5]),
            "depth": int(stats[6]),
            "inference_s": elapsed_nn,
            "seconds": time.perf_counter() - begin,
        }
