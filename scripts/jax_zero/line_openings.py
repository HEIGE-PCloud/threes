"""Export the EMA predictions on the initial boards of a published validation set."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import attention, game, line_model, network, rollout, v1


def openings(weights, games):
    ids = games[:, 0]
    np.testing.assert_array_equal(ids, np.arange(v1.ev.SEED, v1.ev.SEED + len(ids)))
    states = rollout.deal(jnp.asarray(ids, dtype=jnp.uint32))
    legal = jax.vmap(game.actions)(states.board)[0]
    obs = jax.vmap(game.observation)(states, legal)
    logits, values = network.forward(attention.mixed(weights), obs)
    atoms = jnp.asarray(network.SUPPORT)
    data = jax.device_get(
        {
            "games": games,
            "observations": obs,
            "policy": jax.nn.softmax(logits),
            "milestones": jax.nn.sigmoid(values[:, :7]),
            "survival": jax.nn.sigmoid(values[:, 7]),
            "gain": jax.nn.softmax(values[:, 8:33]) @ atoms,
            "final": jax.nn.softmax(values[:, 33:]) @ atoms,
        }
    )
    np.testing.assert_allclose(data["policy"].sum(1), 1, atol=1e-6)
    if not all(np.isfinite(a).all() for a in data.values()):
        raise FloatingPointError("invalid opening predictions")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    checks = v1.read(a.checkpoint / "hashes.json")
    for key in ["model.npz", "validation.npy"]:
        if v1.digest(a.checkpoint / key) != checks[key]:
            raise ValueError(key)
    w = trial.restore(a.checkpoint / "model.npz", line_model.initialize(0))
    games = np.load(a.checkpoint / "validation.npy", allow_pickle=False)
    predictions = openings(w, games)
    with a.out.open("xb") as f:
        np.savez_compressed(f, **predictions)
