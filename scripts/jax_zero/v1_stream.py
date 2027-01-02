"""A continuous actor whose unfinished games survive a checkpoint boundary."""

import subprocess
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from . import actor, game, rollout


@contextmanager
def compressed(path, writing):
    # The checkpoint lives in a staging directory until the whole cycle commits.
    with path.open("xb" if writing else "rb") as f:
        if writing:
            proc = subprocess.Popen(
                ["zstd", "-q", "-1", "-T4"], stdin=subprocess.PIPE, stdout=f
            )
            pipe = proc.stdin
        else:
            proc = subprocess.Popen(["zstd", "-qd"], stdin=f, stdout=subprocess.PIPE)
            pipe = proc.stdout
        with proc, pipe:
            yield (
                SimpleNamespace(read=pipe.read)
                if not writing
                else SimpleNamespace(write=pipe.write)
            )
            if not writing and pipe.read(1):
                raise ValueError("unexpected stream suffix")
        if proc.returncode:
            raise OSError(f"zstd failure {path}")


def put(f, *arrays):
    for x in arrays:
        np.lib.format.write_array(f, np.asarray(x), allow_pickle=False)


def get(f):
    return np.lib.format.read_array(f, allow_pickle=False)


class Games:
    def __init__(self, seed, batch, *, gamma=0.995):
        self.stream = rollout.start(jnp.uint32(seed), batch)
        self.history = actor.Trajectories(batch, gamma)
        self.ready = deque()

    def advance(self, w, version, simulations=256, chunk=8, *, tree="baseline"):
        self.stream, events = rollout.chunk(
            self.stream, w, simulations, self.history.gamma, True, chunk, True, tree
        )
        events = jax.device_get(events)
        self.ready.extend(self.history.push(events, version))
        if tree in rollout.ENDGAME_TREES:
            from .root_trial import ENDGAME_STAGES

            # Rows contain the pre-move board. Step.rank is the post-move rank.
            largest = events.rows[..., :16].max(-1)
            return {
                budget: int(np.count_nonzero(largest >= rank))
                for rank, budget in ENDGAME_STAGES
            }

    def write(self, f):
        h = self.history
        s = jax.device_get(self.stream)
        put(
            f,
            s.ids,
            *s.states,
            s.next_id,
            h.starts,
            [h.tick, len(h.history), len(self.ready)],
        )
        for start, events, version in h.history:
            # Only columns still referenced by an unfinished game are needed.
            ix = h.starts < start + len(events.done)
            put(f, [start, version], *(v[:, ix] for v in events))
        for ep in self.ready:
            put(f, ep[:3], ep.rows)

    @classmethod
    def read(cls, f, *, gamma=0.995):
        obj = cls.__new__(cls)
        ids = get(f)
        state = game.State(*(get(f) for _ in game.State._fields))
        obj.stream = jax.device_put(rollout.Stream(ids, state, get(f)))
        h = obj.history = actor.Trajectories(len(ids), gamma)
        h.starts = get(f)
        h.tick, count, pending = map(int, get(f))
        np.testing.assert_array_equal(h.tick - h.starts, state.moves)
        for _ in range(count):
            start, version = map(int, get(f))

            def expand(arr, start=start):
                result = np.zeros((len(arr), len(ids), *arr.shape[2:]), dtype=arr.dtype)
                result[:, h.starts < start + len(arr)] = arr
                return result

            events = rollout.Step(*(expand(get(f)) for _ in rollout.Step._fields))
            h.history.append((start, events, version))
        obj.ready = deque(
            actor.Episode(*map(int, get(f)), get(f)) for _ in range(pending)
        )
        return obj
