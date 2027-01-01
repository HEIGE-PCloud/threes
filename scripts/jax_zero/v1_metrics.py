"""Loss and search probes. All probes are side-effect free."""

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_eval as ev
from . import architecture_trial as trial
from . import attention, budget, game, learn, network, search

SIZE = 131072


def sample(rows, n, seed):
    rng = np.random.default_rng(seed)
    return rows[rng.choice(len(rows), n, replace=len(rows) < n)]


def fixed(source):
    hold = np.concatenate(
        [learn.read(source / f"gen-{i:04}/self.bin") for i in [398, 399]]
    )
    return sample(hold, SIZE, 398)


@jax.jit
def scalar_losses(weights, batches):
    return jax.lax.map(lambda rows: learn.scalar_terms(weights, rows), batches)


def losses(weights, rows, score_weight=1.0):
    if network.scalar_score(weights):
        policy, mse = scalar_losses(weights, rows.reshape(-1, 1024, 34))
        policy = float(np.mean(np.asarray(policy), dtype=np.float64))
        mse = float(np.mean(np.asarray(mse), dtype=np.float64))
        total = policy + score_weight * mse
        if not np.isfinite(total):
            raise FloatingPointError("nonfinite score probe")
        return {"total": total, "policy": policy, "mse": mse}
    values = np.asarray(budget.evaluate(weights, rows.reshape(-1, 1024, 34)))
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite probe")
    result = dict(
        zip(trial.TERMS, values.mean((0, 1), dtype=np.float64).tolist(), strict=True)
    )
    if score_weight != 1.0:
        result["total"] = (
            result["policy"]
            + score_weight * (result["gain"] + 0.5 * result["final"])
            + 0.25 * result["aux"]
        )
    return result


@jax.jit
def predict(model, rows):
    logits, y = network.forward(model, rows[:, :26])
    atoms = jnp.asarray(network.SUPPORT)
    return (
        jax.nn.softmax(logits),
        jax.nn.softmax(y[:, 8:33]) @ atoms,
        jax.nn.softmax(y[:, 33:]) @ atoms,
        jax.nn.sigmoid(y[:, 7]),
    )


def compare(prior, policy):
    def entropy(p):
        return float(-(p * np.log(np.maximum(p, 1e-12))).sum(1).mean())

    return {
        "agreement": float(np.mean(prior.argmax(1) == policy.argmax(1))),
        "kl": float(
            np.mean(
                np.sum(
                    policy
                    * np.log(np.maximum(policy, 1e-12) / np.maximum(prior, 1e-12)),
                    axis=1,
                )
            )
        ),
        "policy_entropy": entropy(prior),
        "search_entropy": entropy(policy),
        "confidence": float(prior.max(1).mean()),
    }


@jax.jit
def scalar_predict(model, rows):
    return network.predict(model, rows[:, :26])


def diagnostics(model, rows):
    if network.scalar_score(model):
        p, score = jax.device_get(scalar_predict(model, rows))
        gain = network.discounted_gain(model)
        label = "gain" if gain else "final"
        points = score if gain else score * game.SCORE_SCALE
        truth = rows[:, 33 if gain else 32]
        return compare(p, rows[:, 26:30]) | {
            label + "_predicted": float(points.mean()),
            label + "_actual": float(truth.mean()),
            label + "_mae": float(np.abs(points - truth).mean()),
        }
    p, gain, final, alive = jax.device_get(predict(model, rows))
    stats = compare(p, rows[:, 26:30])
    truth = (rows[:, 31] > 50) | (rows[:, 30] == 15)
    stats.update(
        survival_accuracy=float(((alive >= 0.5) == truth).mean()),
        survival_brier=float(np.mean((alive - truth) ** 2)),
    )
    for label, y, x in (("gain", gain, rows[:, 33]), ("final", final, rows[:, 32])):
        stats[label + "_predicted"] = float(y.mean())
        stats[label + "_actual"] = float(x.mean())
        stats[label + "_mae"] = float(abs(y - x).mean())
        ix = np.argsort(y).reshape(8, -1)
        stats[label + "_bins"] = np.stack([y[ix].mean(1), x[ix].mean(1)], 1).tolist()
    return stats


@jax.jit
def probe(w, x, turn, ids):
    s = game.State(
        x[:, :16].astype("i"),
        x[:, 16].astype("i") + 1,
        jnp.rint(x[:, 17:20] * 4).astype("i"),
        turn.astype("i"),
        jnp.rint(x[:, 21] * 21).astype("i"),
    )
    keys = jax.vmap(
        lambda i, t: jax.random.split(jax.random.fold_in(jax.random.key(i), t + 1))[0]
    )(ids, s.moves)
    y = search.search(w, s, keys, 256, 0.995, False)
    return network.predict(w, x)[0], y.policy, y.action


def audit(source):
    p, excess = ev.audit_data(source)
    ix = np.flatnonzero(excess.max(1) >= 0.1 - 1e-8)
    return p["rows"][ix, :26], p["turn"][ix], p["ids"][ix], excess[ix]


def tactical(w, data):
    x, t, ids, excess = data
    p, q, a = jax.device_get(probe(w, x, t, ids))
    return compare(p, q) | {
        "risky": int((excess[np.arange(len(a)), a] >= 0.1 - 1e-8).sum()),
        "positions": len(a),
    }


def evaluate(state, train, held, rolling, tactics, score_weight=1.0):
    raw, _, _, ema, _ = state
    w = attention.mixed(ema)
    valid = losses(ema, held, score_weight)
    tr = losses(ema, train, score_weight)
    res = {
        "fixed": valid,
        "raw": losses(raw, held, score_weight),
        "train": tr,
        "gap": valid["total"] - tr["total"],
        "teacher": diagnostics(w, held[:16384]),
    }
    if tactics is not None:
        res["tactics"] = tactical(w, tactics)
    if rolling is not None:
        res.update(
            rolling=losses(ema, rolling, score_weight),
            recent=diagnostics(w, rolling[:16384]),
        )
    return res
