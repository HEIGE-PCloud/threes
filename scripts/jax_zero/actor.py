"""Continuous self-play. One producer owns the device stream and its episode log."""

from collections import deque
from queue import Full, Queue
from threading import Event, Lock, Thread
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import rollout


class Episode(NamedTuple):
    game_id: int
    first_version: int
    last_version: int
    rows: np.ndarray


class Trajectories:
    """Retain whole host chunks back to the earliest unfinished game.

    Each lane plays one move per tick. A new ID starts on the tick after a
    terminal move. Traverse terminal events in tick order, breaking ties by
    lane, even when a chunk straddles two updates.
    """

    def __init__(self, batch, gamma):
        self.starts = np.zeros(batch, dtype=np.int64)
        self.tick = 0
        self.history = deque()
        self.gamma = gamma

    def push(self, events, version):
        if not np.isfinite(events.rows).all():
            raise FloatingPointError("nonfinite self-play output")
        self.history.append((self.tick, events, version))
        for t, lane in zip(*np.nonzero(events.done)):
            start = self.starts[lane]
            end = self.tick + t + 1
            parts = []
            for offset, chunk, first_version in reversed(self.history):
                lo, hi = max(start - offset, 0), end - offset
                parts.append(rollout.Step(*(x[lo:hi, lane] for x in chunk)))
                if offset <= start:
                    break
            rows = rollout.finish(parts[::-1], self.gamma)
            self.starts[lane] = end
            yield Episode(int(events.ids[t, lane]), first_version, version, rows)
        self.tick += len(events.done)
        oldest = self.starts.min()
        while (
            self.history and self.history[0][0] + len(self.history[0][1].done) <= oldest
        ):
            self.history.popleft()


class Actor:
    """Bounded producer with immutable weight snapshots per compiled chunk."""

    def __init__(self, args, weights, version, gamma, limit):
        self.args = args
        self.gamma = gamma
        self.limit = limit
        self.lock = Lock()
        self.snapshot = version, weights
        self.stop = Event()
        self.queue = Queue(maxsize=args.games)
        self.thread = Thread(target=self._run, name="self-play")

    def publish(self, version, weights):
        with self.lock:
            self.snapshot = version, weights

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.queue.put(item, timeout=0.25)
                return True
            except Full:
                pass
        return False

    def _run(self):
        try:
            a = self.args
            stream = rollout.start(jnp.uint32(a.seed), a.batch)
            trajectories = Trajectories(a.batch, self.gamma)
            sent = 0
            while not self.stop.is_set():
                with self.lock:
                    version, weights = self.snapshot
                stream, events = rollout.chunk(
                    stream, weights, a.simulations, self.gamma, True, a.chunk, True
                )
                for game in trajectories.push(jax.device_get(events), version):
                    if not self._put(game):
                        return
                    sent += 1
                    if sent == self.limit:
                        return
        except BaseException as error:  # noqa: BLE001 - relay worker failures to the consumer
            self._put(error)

    def take(self):
        for _ in range(self.args.games):
            item = self.queue.get()
            if isinstance(item, BaseException):
                raise item
            yield item

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
