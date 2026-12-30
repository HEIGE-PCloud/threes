"""Recover the original finite trial trajectories with its exact batch shape."""

import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scripts.jax_zero import network, rollout, search_trial

trial = Path("trial")
c = json.loads((trial / "settings.json").read_text())
model = Path("model.npz")
assert hashlib.sha256(model.read_bytes()).hexdigest() == c["sha256"]["128"]
w, gamma = network.load(model)
assert c["generations"] == [128] and not c["explore"] and gamma == c["discount"]
assert jax.default_backend() == "gpu"
games = np.genfromtxt(trial / "games-256.csv", delimiter=",", skip_header=1, dtype=int)
games = games[games[:, 2].argsort()]
assert np.array_equal(games[:, 2], np.arange(c["seed"], c["seed"] + 512))
idx = np.where(games[:, 3] < 500)[0]
assert len(idx) == 76
np.save("selected.npy", games[idx])
weights = search_trial.stack([w])
stream = search_trial.stack([rollout.start(jnp.uint32(c["seed"]), 512)])
advance = jax.vmap(rollout.chunk, in_axes=(0, 0, None, None, None, None, None))
t = time.monotonic()
parts = []
for i in range(0, max(games[idx, 3]), 8):
    stream, ev = advance(stream, weights, 256, gamma, False, 8, True)
    ev = jax.device_get(ev)
    parts.append(rollout.Step(*(a[0][:, idx] for a in ev)))
    if i % 64 == 56:
        print(i + 8, "moves", round(time.monotonic() - t, 1), "seconds", flush=True)
events = rollout.Step(*(np.concatenate(xs) for xs in zip(*parts, strict=True)))
valid = events.ids == games[idx, 2]
assert np.isfinite(events.rows[valid]).all()
done = valid & events.done
match = (
    (valid.sum(0) == games[idx, 3])
    & (done.sum(0) == 1)
    & ((events.points * done).sum(0) == games[idx, 4])
    & ((events.rank * done).sum(0) == games[idx, 5])
)
print("Matched", match.sum(), "/76", "mismatches", games[idx[~match], 2], flush=True)
np.savez("trace.npz", **events._asdict(), valid=valid, match=match)

if not match.all():
    raise RuntimeError("replay mismatch")
public = events.rows[:, :, :17].copy()
public[:, :, 16] += 1
public[~valid] = 0
public.astype("uint8").tofile("public.bin")
