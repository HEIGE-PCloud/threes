"""Frozen-quarter calibration. The two deep references never vote during play."""

import jax
import numpy as np
from jax import random

from . import budget_search, distill_trial, efficiency, line_prepare, line_speed, search
from . import training_search as ts
from . import v1_eval as ev

SIZE = 8192
CALIBRATE = (45, 46)
CHECK = (47, 48)
ROUNDS = 4


def fit(x, y):
    """Regularized logistic ranking. Fold scaling into weights; top-k ignores bias."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not 0 < y.sum() < len(y) or not np.isfinite(x).all():
        raise ValueError("need finite features and both outcomes")
    scale = x.std(0).clip(1e-5)
    z = np.column_stack([np.ones(len(x)), (x - x.mean(0)) / scale])
    w = np.zeros(z.shape[1])
    penalty = np.eye(len(w)) * 10
    penalty[0, 0] = 0
    for _ in range(20):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -32, 32)))
        delta = np.linalg.solve(
            (z.T * (p * (1 - p))) @ z + penalty, z.T @ (p - y) + penalty @ w
        )
        w -= delta
        if np.max(np.abs(delta)) < 1e-7:
            break
    return tuple(map(float, w[1:] / scale))


def benefit_fit(x, gain):
    """Ridge estimates signed gains, including reversals from a good move."""
    x = np.asarray(x, dtype=np.float64)
    scale = x.std(0).clip(1e-5)
    z = (x - x.mean(0)) / scale
    coef = np.linalg.solve(z.T @ z + 50 * np.eye(z.shape[1]), z.T @ gain)
    return tuple(map(float, coef / scale))


@jax.jit
def prefix(model, states, keys):
    a, b, c, d = budget_search.snapshots(
        model, states, keys, (128, 256, 512, 2048), explore=True, greedy=True
    )
    root, _ = search.initialize(search.evaluate(model, states)[1], keys, 0, True)
    return (
        ts.features(a, b, states.board),
        ts.features(b, c, states.board),
        b.action,
        c.action,
        d.action,
        root.prior,
        d.policy,
        d.visits,
    )


@jax.jit
def teacher(model, states, keys, root_keys):
    (result,) = budget_search.snapshots(
        model, states, keys, (2048,), explore=True, greedy=True, root_keys=root_keys
    )
    return result.action, result.policy


def label(first, second, action):
    return (first == second) & (first != action)


def read_panel(s, model, g, full=None):
    path = s.a.root / f"gen-{g:04}"
    distill_trial.verified(path, ["episodes.npy", "replay.zst"])
    states, keys, _ = efficiency.panel(path, SIZE, s.a.seed + g)
    done = 3 * (g - CALIBRATE[0])
    s.progress(f"Gen {g} · continued tree", done, 12, "searches")
    *data, policy, visits = jax.device_get(prefix(model, states, keys))
    refs = []
    for k in (1, 2):
        s.progress(f"Gen {g} · deep reference {k} / 2", done + k, 12, "searches")
        # Each reference uses distinct draw streams. All three searches use
        # the same root perturbation to isolate the effect of deeper planning.
        other = jax.vmap(lambda key, k=k: random.fold_in(key, 0x50000000 + k))(keys)
        refs.append(jax.device_get(teacher(model, states, other, keys)))
    (a, p), (b, q) = refs
    panel = (*data, a, b, (p + q) / 2)
    if full is not None:
        # Reuse the continued tree. Its simulated draws are independent of
        # both reference searches. No timing for this multi-output diagnostic.
        r = search.Result(None, policy, data[4], visits, None)
        full.append(evaluate(r, panel, 256))
    return (model, states, keys), panel


def benefit(a, b, old, new):
    """+1 for a correction, -1 for losing agreement, 0 without consensus."""
    return (a == b) * ((a == new).astype(float) - (a == old).astype(float))


def calibrate(panels, *, signed=False):
    x, y, base, mid, deep, _, a, b, _ = map(np.concatenate, zip(*panels, strict=True))
    # Do not train the gate on forced moves. The deeper gate learns only
    # from positions the first gate would promote, using per-batch quotas.
    eligible = x[:, 9] > 1
    if signed:
        # Half of the promoted batch stops at 512, the other half at 2048.
        gain = 0.5 * (benefit(a, b, base, mid) + benefit(a, b, base, deep))
        first = benefit_fit(x[eligible], gain[eligible])
    else:
        first = fit(x[eligible], label(a, b, base)[eligible])
    scores = np.where(eligible, x @ first, -np.inf).reshape(len(panels), -1)
    keep = scores.shape[1] // 4
    ids = np.argpartition(-scores, keep - 1, axis=1)[:, :keep]
    selected = (ids + np.arange(len(panels))[:, None] * scores.shape[1]).ravel()
    if signed:
        second = benefit_fit(y[selected], benefit(a, b, mid, deep)[selected])
    else:
        second = fit(y[selected], label(a, b, mid)[selected])
    return first, second


def evaluate(result, panel, base):
    _, _, shallow, _, _, prior, a, b, target = panel
    # Ignore the extra stochastic action sample on the first 24 moves.
    # Ties follow exactly the same root prior rule as search.finish.
    policy = np.asarray(result.policy)
    visits = np.asarray(result.visits)
    count = visits.sum(1)
    if (
        not np.isfinite(policy).all()
        or not np.allclose(policy.sum(1), 1)
        or np.any(count <= 0)
    ):
        raise ValueError("invalid replay target")
    best = np.where(policy == policy.max(1, keepdims=True), prior, -1)
    action = 3 - best[:, ::-1].argmax(1)
    fix = label(a, b, shallow)
    correct = (action == a) & (a == b)
    broken = (a == b) & (a == shallow) & (a != action)
    return np.column_stack(
        [
            fix,
            fix & correct,
            broken,
            a == b,
            correct,
            action != shallow,
            np.abs(policy - target).sum(1) * 0.5,
            count,
            fix & (count > base),
            fix & (count == 2048),
        ]
    )


def metrics(records):
    fix, corrected, broken, consensus, correct, changed, tv, counts, promoted, deep = (
        np.concatenate(records).T
    )
    denom = max(fix.sum(), 1)
    return {
        "positions": len(counts),
        "simulations": float(counts.mean()),
        "repeatable_changes": int(fix.sum()),
        "promoted_fraction": float(promoted.sum() / denom),
        "deep_fraction": float(deep.sum() / denom),
        "recovered_fraction": float(corrected.sum() / denom),
        "recovered": int(corrected.sum()),
        "lost": int(broken.sum()),
        "net": int(corrected.sum() - broken.sum()),
        "agreement": float(correct.sum() / max(consensus.sum(), 1)),
        "consensus": int(consensus.sum()),
        "action_changes": int(changed.sum()),
        "policy_tv": float(tv.mean()),
    }


def run(a):
    s = line_prepare.Study(a)
    del s.settings["games"], s.settings["game_seed"]
    s.settings.update(
        calibration=CALIBRATE,
        check=CHECK,
        batch=SIZE,
        features=ts.FEATURES,
        model="wideq-96000",
        milestones=[1, 2, 4, 8],
        rounds=ROUNDS,
        explore=True,
    )
    model = search.outcome_model(line_prepare.checkpoint(a, "wideq"), milestones=True)
    fit_rows = [read_panel(s, model, g)[1] for g in CALIBRATE]
    first, second = calibrate(fit_rows)
    learned = ts.Plan("learned", first, second)
    net = ts.Plan("learned", *calibrate(fit_rows, signed=True))
    small = ts.Plan("learned", first, second, 32)
    plans = {
        "base": ("Fixed 256", 256, "baseline"),
        "lean": ("Fixed 368", 368, "baseline"),
        "fixed": ("Fixed 512", 512, "baseline"),
        "random": ("Random", 256, ts.Plan("random")),
        "margin": ("Close votes", 256, ts.Plan()),
        "drift": ("Vote drift", 256, ts.Plan("drift")),
        "learned": ("Predict disagreement", 256, learned),
        "net": ("Predict net benefit", 256, net),
        "small": ("Learned · lower cost", 256, small),
    }
    s.settings["plans"] = {
        name: p.settings(SIZE, n)
        for name, (_, n, p) in plans.items()
        if p != "baseline"
    }
    ev.save(a.output / "plans.json", s.settings["plans"])
    full = []
    checks = [read_panel(s, model, g, full) for g in CHECK]
    runners = {}
    seconds = {key: [] for key in plans}
    for i, (name, (title, n, plan)) in enumerate(plans.items()):
        s.progress(f"Checking {title}", i, len(plans), "methods")
        fn = jax.jit(efficiency.policy(plan, n, True))
        runners[name] = fn
        records = []
        for args, panel in checks:
            r, mask = jax.device_get(fn(*args))
            counts = r.visits.sum(1)
            if plan == "baseline":
                np.testing.assert_array_equal(counts, n)
                if n in (256, 512):
                    np.testing.assert_array_equal(
                        r.action[args[1].moves >= 24],
                        panel[2 if n == 256 else 3][args[1].moves >= 24],
                    )
            else:
                cfg = plan.settings(SIZE, n)
                np.testing.assert_array_equal(
                    np.unique(counts, return_counts=True),
                    [cfg["budgets"], cfg["lanes"]],
                )
                np.testing.assert_array_equal(mask, counts == 2048)
            records.append(evaluate(r, panel, 256))
        s.rows[name] = {"label": title, **metrics(records)}
        ev.save(a.output / "screen.json", s.info)
    for i in range(ROUNDS):
        args = checks[i % len(checks)][0]
        for j, name in enumerate(line_speed.order(list(plans), i)):
            s.progress(
                f"Timing {plans[name][0]}",
                i * len(plans) + j,
                ROUNDS * len(plans),
                "timings",
            )
            elapsed, _ = efficiency.elapsed(runners[name], args, 1)
            seconds[name].append(elapsed)
    for name, row in s.rows.items():
        sec = float(np.median(seconds[name]))
        row.update(
            timings=seconds[name],
            positions_per_second=SIZE / sec,
            relative_time=sec / float(np.median(seconds["base"])),
        )
    s.rows["deep"] = {"label": "Fixed 2,048 (reference)", **metrics(full)}
    m = s.rows["learned"]
    control = s.rows["fixed"]
    diff = m["net"] - control["net"]
    verdict = "Tied on agreement with both deep searches."
    if diff:
        direction = "Yes. Agreement rose" if diff > 0 else "No. Agreement fell"
        verdict = (
            f"{direction} by {abs(diff) / m['consensus'] * 100:.2f} percentage points."
        )
    s.finish(
        verdict,
        f"The learned rule recovered {m['recovered_fraction']:.1%} of repeatable changes. It corrected {m['recovered']} moves and lost {m['lost']} agreements. Search took {m['relative_time']:.2f}× the fixed 256 time.",
        "Compare net corrections, policy distance and elapsed time. Agreement with independent deeper searches is a proxy. It does not establish better scores or faster learning.",
        len(plans) * ROUNDS,
        "timings",
    )
