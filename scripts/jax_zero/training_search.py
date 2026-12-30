"""Staged search for self-play. The quotas keep GPU batch shapes static."""

import math
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
from jax import lax, random

from . import budget_search, search

FEATURES = (
    "gap",
    "log_gap",
    "leader_share",
    "recent_gap",
    "lost_lead",
    "policy_drift",
    "retreat",
    "challenger_advantage",
    "q_spread",
    "options",
    "empty",
    "rank",
)


@dataclass(frozen=True)
class Plan:
    mode: str = "margin"
    first: tuple = ()
    second: tuple = ()
    deep_divisor: int = 8
    # A nonzero multiple extends the first quarter once, skipping reranking.
    direct: int = 0

    def __post_init__(self):
        if self.mode not in ("margin", "random", "drift", "learned", "policy"):
            raise ValueError("unknown selector")
        if self.deep_divisor not in (8, 32):
            raise ValueError("invalid deep quota")
        if self.direct not in (0, 2, 3, 4) or (self.direct and self.deep_divisor != 8):
            raise ValueError("invalid direct extension")
        for i, coef in enumerate((self.first, self.second)):
            learned = self.mode == "learned" and (i == 0 or not self.direct)
            size = len(FEATURES) if learned else 0
            if len(coef) != size or not all(math.isfinite(x) for x in coef):
                raise ValueError("invalid selector weights")

    def sizes(self, batch):
        return max(1, batch // 4), max(1, batch // self.deep_divisor)

    def settings(self, batch, base):
        mid, deep = self.sizes(batch)
        if self.direct:
            budgets, lanes = [base, self.direct * base], [batch - mid, mid]
        else:
            budgets = [base, 2 * base, 8 * base]
            lanes = [batch - mid, mid - deep, deep]
        return {
            "tree": "staged",
            "features": list(FEATURES),
            "selector": asdict_json(self),
            "simulations": sum(n * k for n, k in zip(budgets, lanes, strict=True))
            / batch,
            "budgets": budgets,
            "lanes": lanes,
            "policy_labels": "all",
        }

    @classmethod
    def from_settings(cls, settings, batch, base):
        """Restore a hashable JIT argument. Reject changes to the actor layout."""
        try:
            raw = settings["selector"]
            plan = cls(
                mode=raw["mode"],
                first=tuple(raw["first"]),
                second=tuple(raw["second"]),
                deep_divisor=raw["deep_divisor"],
                direct=raw.get("direct", 0),
            )
        except (TypeError, KeyError) as err:
            raise ValueError("invalid selector settings") from err
        if plan.settings(batch, base) != settings:
            raise ValueError("incompatible search schedule or features")
        return plan


def asdict_json(plan):
    data = dict(asdict(plan), first=list(plan.first), second=list(plan.second))
    if not plan.direct:
        del data["direct"]
    return data


def features(before, now, boards):
    """Only prefix information. Use greedy leaders, never sampled early moves."""
    p = now.policy
    i = jnp.arange(len(p))
    best = now.action
    top = jax.nn.one_hot(best, 4, dtype=bool)
    other = jnp.where(top, -1.0, p)
    gap = p[i, best] - other.max(1)
    recent = 2 * p - before.policy
    last_gap = recent[i, best] - jnp.where(top, -2.0, recent).max(1)
    q = now.total / jnp.maximum(1, now.visits)
    # Normalize by the value scale so score and probability heads both work.
    q = q / jnp.maximum(1e-5, jnp.abs(q).max(1, keepdims=True))
    valid = now.visits > 0
    beat = jnp.where(valid & ~top, q, -2.0).max(1) - q[i, best]
    return jnp.stack(
        [
            gap,
            jnp.log1p(256 * gap),
            p[i, best],
            last_gap,
            before.action != best,
            0.5 * jnp.abs(p - before.policy).sum(1),
            gap - last_gap,
            beat,
            jnp.where(valid, q, -2.0).max(1) - jnp.where(valid, q, 2.0).min(1),
            valid.sum(1),
            (boards == 0).sum(1),
            boards.max(1),
        ],
        axis=1,
    ).astype(jnp.float32)


def select(before, now, boards, keys, count, mode, coef=(), *, prior=None):
    """Break ties using per-game keys. Avoid forced moves and immediate wins."""
    tie = jax.vmap(lambda k: random.uniform(random.fold_in(k, 0x40000000)))(keys)
    if mode == "random":
        priority = tie
    elif mode == "policy":
        # Use the model's original legal-move prior. Exploration noise is
        # deliberately added to PUCT, never to this confidence measurement.
        if prior is None:
            raise ValueError("policy routing requires the clean root prior")
        prob, _ = lax.top_k(prior, 2)
        priority = prob[:, 1] - prob[:, 0] + tie * 1e-7
    elif mode == "margin":
        votes, _ = lax.top_k(now.visits, 2)
        priority = tie - (votes[:, 0] - votes[:, 1])
    else:
        x = features(before, now, boards)
        if mode == "drift":
            # Extrapolate the latest vote gap by another half budget.
            priority = -(x[:, 0] + x[:, 3]) + tie * 1e-5
        elif mode == "learned":
            priority = x @ jnp.asarray(coef, jnp.float32) + tie * 1e-5
        else:
            raise ValueError(mode)
    eligible = (now.visits > 0).sum(1) > 1
    # Static filler slots are needed only if fewer than count lanes have a choice.
    return lax.top_k(jnp.where(eligible, priority, -jnp.inf), count)[1]


def run(weights, states, keys, base, gamma, explore, plan):
    """Probe two halves, compact survivors and scatter normalized labels."""
    if base < 2 or base % 2:
        raise ValueError("staged search requires a positive even base")
    mid, deep = plan.sizes(len(keys))
    obs, root = search.evaluate(weights, states)
    prior = root.prior
    root, tree = search.initialize(root, keys, base, explore)

    def probe(t, start):
        t = search.grow(weights, states, keys, t, start, start + base // 2, gamma)
        return t, (t.visits[:, 0], t.total[:, 0])

    tree, (vs, qs) = lax.scan(probe, tree, jnp.array([0, base // 2]))
    before = search.finish(obs, root, states, keys, vs[0], qs[0], base // 2, False)
    now = search.finish(obs, root, states, keys, vs[1], qs[1], base, False)
    result = search.finish(obs, root, states, keys, vs[1], qs[1], base, explore)
    lanes = jnp.arange(len(keys))
    stages = (
        (base, 2 * base, mid, plan.first),
        (2 * base, 8 * base, deep, plan.second),
    )
    if plan.direct:
        stages = ((base, plan.direct * base, mid, plan.first),)
    for start, stop, keep, coef in stages:
        ids = select(
            before, now, states.board, keys, keep, plan.mode, coef, prior=prior
        )
        prior = prior[ids]
        lanes = lanes[ids]
        obs, root, states, keys, before = jax.tree.map(
            lambda x, ids=ids: x[ids], (obs, root, states, keys, now)
        )
        tree = budget_search._compact(tree, ids, stop - start)
        tree = search.grow(weights, states, keys, tree, start, stop, gamma)
        args = (obs, root, states, keys, tree.visits[:, 0], tree.total[:, 0], stop)
        now = search.finish(*args, False)
        sampled = search.finish(*args, explore)
        result = jax.tree.map(
            lambda x, y, lanes=lanes: x.at[lanes].set(y), result, sampled
        )
    mask = jnp.zeros(len(result.action), bool).at[lanes].set(True)
    return result, mask
