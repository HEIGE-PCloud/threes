"""Re-score the original decision positions without playing a different game."""

import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import random
from scripts.jax_zero import game, network, search


def states(rows, turn):
    return game.State(
        rows[:, :16].astype("i"),
        rows[:, 16].astype("i") + 1,
        np.rint(rows[:, 17:20] * 4).astype("i"),
        turn.astype("i"),
        np.rint(rows[:, 21] * 21).astype("i"),
    )


def keys(ids, moves):
    return jax.vmap(lambda i, t: random.split(random.fold_in(random.key(i), t + 1)))(
        ids, moves
    )


def fields(weights, s):
    obs, ev = search.evaluate(weights, s)
    _, y = network.forward(weights, obs)
    return ev.prior, ev.value, jax.nn.sigmoid(y[:, 7])


@partial(jax.jit, static_argnames=("n",))
def analyze(w, s, ids, n):
    pair = keys(ids, s.moves)
    result = search.search(w, s, pair[:, 0], n, 0.995, False)
    return result.action, result.visits, result.total


@jax.jit
def checks(w, s, ids, visits):
    p, v, h = fields(w, s)
    act = search.last_max(jnp.where(visits == visits.max(1, keepdims=True), p, -1.0))
    pair = keys(ids, s.moves)
    draws = jax.vmap(lambda k: random.uniform(k, (5,)))(pair[:, 1])
    after, _ = jax.vmap(game.transition)(s, act, draws)
    legal, *_ = jax.vmap(game.actions)(after.board)
    return (
        act,
        p,
        v,
        h,
        jax.vmap(game.observation)(after, legal),
        jax.vmap(game.score)(after.board),
        jax.vmap(game.terminal)(after.board),
    )


# Use independent samples of legal chance outcomes to screen for dangerous
# decisions. Evaluate outcomes with the same noise for each direction.
@jax.jit
def screen(w, s, ids):
    q = jax.vmap(lambda k: random.uniform(random.fold_in(k, 1729), (48, 5)))(
        keys(ids, s.moves)[:, 0]
    )

    def one(d):
        after, _ = jax.vmap(
            jax.vmap(game.transition, in_axes=(None, None, 0)), in_axes=(0, None, 0)
        )(s, d, q)
        flat = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), after)
        _, v, h = fields(w, flat)
        terminal = jax.vmap(game.terminal)(flat.board)
        gain = (
            jax.vmap(game.score)(flat.board).reshape(-1, 48)
            - jax.vmap(game.score)(s.board)[:, None]
        )
        return jnp.where(terminal, 0.0, h).reshape(-1, 48).mean(1), (
            gain + 0.995 * jnp.where(terminal, 0.0, v).reshape(-1, 48)
        ).mean(1)

    return jax.lax.map(one, jnp.arange(4))


def chunked(f, n, width):
    results = []
    start = time.monotonic()
    for pos in range(0, n, width):
        idx = np.minimum(np.arange(width) + pos, n - 1)
        result = jax.device_get(f(idx))
        results.append(tuple(a[: n - pos] for a in result))
        if pos % (width * 8) == 0:
            print(
                "processed",
                min(n, pos + width),
                "in",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    return tuple(np.concatenate(a) for a in zip(*results, strict=True))


if __name__ == "__main__":
    assert jax.default_backend() == "gpu"
    data = np.load("trace.npz")
    assert data["match"].all()
    selected = np.load("selected.npy")
    turn, lane = np.nonzero(data["valid"])
    ids = selected[lane, 2].astype("uint32")
    rows = data["rows"][turn, lane]
    state = states(rows, turn)
    w, discount = network.load(Path("model.npz"))
    assert discount == 0.995

    def get(i):
        return jax.tree.map(lambda a: a[i], state)

    visits = np.rint(256 * rows[:, 26:30]).astype("i")
    assert np.all(visits.sum(1) == 256)
    act, p, v, h, obs, points, done = chunked(
        lambda i: checks(w, get(i), ids[i], visits[i]), len(ids), 512
    )
    assert np.array_equal(done, data["done"][turn, lane])

    # Match each observed transition against the eligible top-visit actions.
    @jax.jit
    def possible(s, ids):
        u = jax.vmap(lambda k: random.uniform(k, (5,)))(keys(ids, s.moves)[:, 1])

        def outcome(d):
            nxt, _ = jax.vmap(game.transition, in_axes=(0, None, 0))(s, d, u)
            return (
                nxt.board,
                jax.vmap(game.score)(nxt.board),
                jax.vmap(game.terminal)(nxt.board),
            )

        return tuple(x.swapaxes(0, 1) for x in jax.vmap(outcome)(jnp.arange(4)))

    b, sc, end = chunked(lambda i: possible(get(i), ids[i]), len(ids), 512)
    m = visits == visits.max(1, keepdims=True)
    m &= sc == data["points"][turn, lane, None]
    m &= end == data["done"][turn, lane, None]
    m &= b.max(2) == data["rank"][turn, lane, None]
    m[~done] &= (b[~done] == data["rows"][turn[~done] + 1, lane[~done], None, :16]).all(
        2
    )
    ix = np.arange(len(turn))
    diff = ~m[ix, act]
    print(
        "different ties",
        sum(diff),
        "ambiguous",
        sum(m.sum(1) > 1),
        "no match",
        sum(~m.any(1)),
        flush=True,
    )
    for j in ix[diff][:5]:
        print(
            "discrepancy",
            ids[j],
            turn[j],
            visits[j],
            p[j],
            m[j],
            act[j],
            done[j],
            flush=True,
        )
    assert (m.sum(1) == 1).all()
    act = np.where(diff, m.argmax(1), act)
    _, _, _, _, obs, points, done = chunked(
        lambda i: checks(w, get(i), ids[i], np.eye(4, dtype="i")[act[i]]), len(ids), 512
    )
    assert np.array_equal(points, data["points"][turn, lane])
    assert np.allclose(obs[~done], data["rows"][turn[~done] + 1, lane[~done], :26])
    print("verified actions", len(act), flush=True)
    np.savez(
        "positions.npz",
        rows=rows,
        ids=ids,
        turn=turn,
        lane=lane,
        action=act,
        prior=p,
        value=v,
        survival=h,
        visits=visits,
        left=selected[lane, 3] - turn,
    )
    if not Path("screen.npz").exists():
        hp, gain = chunked(
            lambda i: tuple(x.T for x in screen(w, get(i), ids[i])), len(ids), 256
        )
        legal = rows[:, 22:26] == 0
        assert np.isfinite(hp).all() and np.isfinite(gain).all()
        np.savez(
            "screen.npz",
            survival=np.where(legal, hp, -1.0),
            gain=np.where(legal, gain, -1.0),
        )
    for n in (256, 512, 1024):
        if Path(f"root{n}.npz").exists():
            continue
        print("budget", n, flush=True)
        a, count, total = chunked(
            lambda i, n=n: analyze(w, get(i), ids[i], n), len(ids), 1024
        )
        assert np.all(count.sum(1) == n) and np.isfinite(total).all()
        print(
            n,
            "actions matching original",
            int((a == act).sum()),
            "identical visits",
            int((count == visits).all(1).sum()),
            flush=True,
        )
        np.savez(f"root{n}.npz", action=a, visits=count, total=total)
