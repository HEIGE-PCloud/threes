"""Swap just one move and continue for 50 swipes under frozen Gen 128."""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from roots import keys, states
from scripts.jax_zero import game, network, search

HORIZON = 50
WIDTH = 8192
DRAWS = 48


def advance(s, ids, action):
    u = jax.vmap(lambda k: random.uniform(k, (5,)))(keys(ids, s.moves)[:, 1])
    after, _ = jax.vmap(game.transition)(s, action, u)
    return (
        after,
        jax.vmap(game.terminal)(after.board),
        jax.vmap(game.score)(after.board),
    )


@jax.jit
def run(w, s, ids, forced):
    start = jax.vmap(game.score)(s.board)
    after, dead, points = advance(s, ids, forced)

    # Never search a terminal board. Dead lanes keep their last live input
    # and cannot contribute any more points or moves.
    def keep(mask, new, old):
        return jax.tree.map(
            lambda x, y: jnp.where(mask.reshape((-1,) + (1,) * (x.ndim - 1)), x, y),
            new,
            old,
        )

    def step(carry, t):
        s, dead, life, points, gain = carry
        actions = search.search(
            w, s, keys(ids, s.moves)[:, 0], 256, 0.995, False
        ).action
        after, done, y = advance(s, ids, actions)
        gain += jnp.where(dead, 0.0, (y - points) * 0.995**t)
        life += (~dead).astype(jnp.int32)
        return (
            keep(~(dead | done), after, s),
            dead | done,
            life,
            jnp.where(dead, points, y),
            gain,
        ), None

    init = (
        keep(~dead, after, s),
        dead,
        jnp.ones_like(points),
        points,
        (points - start).astype(jnp.float32),
    )
    (_, dead, life, y, gain), _ = lax.scan(step, init, jnp.arange(1, HORIZON))
    return ~dead, life, y - start, gain


def test(w, positions, index, direction, ids, filename):
    values = []
    assert len(index) == len(direction) == len(ids)
    assert np.all(positions["rows"][index, 22 + direction] == 0)
    st = states(positions["rows"], positions["turn"])
    start = time.monotonic()
    for j in range(0, len(ids), WIDTH):
        b = np.minimum(np.arange(WIDTH) + j, len(ids) - 1)
        out = run(
            w,
            jax.tree.map(lambda a, b=b: a[index[b]], st),
            ids[b].astype("uint32"),
            direction[b].astype("i"),
        )
        values.append(tuple(x[: len(ids) - j] for x in jax.device_get(out)))
        print(
            filename,
            min(len(ids), j + WIDTH),
            "/",
            len(ids),
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    alive, life, points, gain = [np.concatenate(x) for x in zip(*values, strict=True)]
    np.savez(
        filename,
        index=index,
        action=direction,
        ids=ids,
        alive=alive,
        life=life,
        points=points,
        gain=gain,
    )
    return alive


def load():
    p = dict(np.load("positions.npz"))
    risk = np.loadtxt("risk.csv", delimiter=",")
    risk = risk[np.lexsort((risk[:, 0], risk[:, 1]))]
    assert np.array_equal(risk[:, :2], np.c_[p["lane"], p["turn"]])
    p["rust"] = risk[:, 2].astype("i")
    p["risk1"] = risk[:, 3:7]
    p["risk4"] = risk[:, 7:11]
    valid = p["rows"][:, 22:26] == 0
    assert np.array_equal(p["risk4"] >= 0, valid)
    assert np.all(p["risk1"] <= p["risk4"] + 1e-7)
    assert np.all(p["risk4"] <= 1.000001)
    assert np.all(valid[np.arange(len(risk)), p["rust"]])
    return p


def candidates(p, hp):
    # First warning and maximum predicted survival gap over the whole game.
    # Screening sees only public positions, not the next actual spawn.
    ix = np.arange(len(p["ids"]))
    alt = p["rust"]
    orig = p["action"]
    gap = hp[ix, alt] - hp[ix, orig]
    risk = p["risk4"][ix, orig] - p["risk4"][ix, alt]
    peak = []
    first = []
    for i in np.unique(p["lane"]):
        d = ix[(p["lane"] == i) & (orig != alt)]
        assert len(d)
        high = d[np.argmax(gap[d])]
        warning = d[(gap[d] >= 0.15) | (risk[d] >= 0.10)]
        peak.append(high)
        if len(warning):
            first.append(warning[0])
    return np.asarray(peak), np.asarray(first, dtype=int)


if __name__ == "__main__":
    assert jax.default_backend() == "gpu"
    w, g = network.load(Path("model.npz"))
    assert g == 0.995
    p = load()
    obs = p["rows"]
    # Same original draws. Include every legal direction, including the
    # original as a control, on every turn within 50 moves of the loss.
    index, act = np.nonzero((p["left"] <= HORIZON)[:, None] & (obs[:, 22:26] == 0))
    alive = test(w, p, index, act, p["ids"][index], "hindsight.npz")
    control = act == p["action"][index]
    print("control survivors", alive[control].sum(), "/", control.sum(), flush=True)
    peak, first = candidates(p, np.load("screen.npz")["survival"])
    cases = np.unique(np.r_[peak, first])
    np.savez("candidates.npz", peak=peak, first=first, cases=cases)
    print("cases", len(cases), "peak", len(peak), "first", len(first), flush=True)
    # Same independent random stream per pair. After that single differing
    # move, both sides play the same frozen 256-simulation agent.
    case, direction = np.nonzero(obs[cases, 22:26] == 0)
    index = np.repeat(cases[case], DRAWS)
    act = np.repeat(direction, DRAWS)
    ids = (200000000 + case[:, None] * DRAWS + np.arange(DRAWS)).reshape(-1)
    alive = test(w, p, index, act, ids, "fresh.npz")
    print("fresh paths", len(alive), flush=True)
