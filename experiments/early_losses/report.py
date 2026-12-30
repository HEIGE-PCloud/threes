"""Paired, game-level summaries for the early-loss audit."""

import csv
import math
from pathlib import Path

import numpy as np
from branches import DRAWS, load

DIR = "UDLR"


def tile(rank):
    r = int(rank)
    return r if r < 3 else 3 << (r - 3)


def paired_p(x, y):
    plus, minus = int((y > x).sum()), int((y < x).sum())
    n = plus + minus
    return min(
        1.0, 2 * sum(math.comb(n, i) for i in range(min(plus, minus) + 1)) / 2**n
    )


def game_stats(p, agents):
    n = len(p["ids"])
    ix = np.arange(n)

    def tally(mask):
        return [int(mask.sum()), len(np.unique(p["ids"][mask]))]

    print("N", n, "games", len(np.unique(p["ids"])))
    for key in ("risk1", "risk4"):
        risk = p[key]
        best = np.where(risk < 0, np.inf, risk).min(1)
        for name, act in agents.items():
            excess = risk[ix, act] - best
            print(
                key,
                name,
                "excess >0, >=10pp, >=25pp",
                *[tally(excess > limit) for limit in [1e-7, 0.0999999, 0.2499999]],
            )
        for thresh in (0.5, 0.999999):
            print(key, "unavoidable", thresh, tally(best >= thresh))
    for lo, hi in [
        (1, 5),
        (6, 15),
        (16, 30),
        (31, 50),
        (51, 100),
        (101, 500),
        (1, 500),
    ]:
        m = (p["left"] >= lo) & (p["left"] <= hi)
        print(
            "remaining",
            lo,
            hi,
            "N",
            m.sum(),
            "surv pred",
            round(p["survival"][m].mean(), 3),
            "discounted gain",
            round(p["value"][m].mean()),
            "empty",
            round((p["rows"][m, :16] == 0).sum(1).mean(), 2),
            "agree rust",
            {
                k: round(float((v[m] == p["rust"][m]).mean()), 3)
                for k, v in agents.items()
                if k != "rust"
            },
        )


def review(p, agents, fresh, hindsight, screen, roots):
    chosen = np.load("candidates.npz")
    peak, first, cases = [chosen[x] for x in ("peak", "first", "cases")]
    rows = np.arange(len(p["ids"]))

    risk = p["risk4"]
    danger = np.flatnonzero(
        risk[rows, p["action"]] - np.where(risk < 0, 2, risk).min(1) >= 0.10 - 1e-8
    )
    firstdanger = np.array(
        [min(danger[p["lane"][danger] == x]) for x in np.unique(p["lane"][danger])]
    )
    extra = np.load("extra.npz")
    extra_cases = np.unique(extra["index"])
    assert np.array_equal(extra_cases, np.setdiff1d(danger, cases))
    original_order = np.r_[cases, extra_cases]
    fresh = {k: np.concatenate([fresh[k], extra[k]]) for k in fresh}
    cases = np.sort(original_order)

    def unpack(key, study):
        tab = np.full((len(cases), 4, DRAWS), np.nan)
        loc = np.searchsorted(cases, study["index"])
        serial = study["ids"] - 200000000
        assert np.array_equal(original_order[serial // DRAWS], study["index"])
        draw = serial % DRAWS
        assert (draw >= 0).all() and (draw < DRAWS).all()
        tab[loc, study["action"], draw] = study[key]
        assert np.isfinite(tab).sum() == len(draw)
        assert np.isfinite(tab).all(axis=-1).sum() * DRAWS == len(draw)
        return tab

    alive = unpack("alive", fresh)
    gains = unpack("gain", fresh)
    life = unpack("life", fresh)

    def take(a, idx, d):
        return a[np.searchsorted(cases, idx), d[idx]]

    def mean_ci(v):
        rng = np.random.default_rng(128)
        return np.round(
            np.r_[
                v.mean(),
                np.percentile(rng.choice(v, (10000, len(v))).mean(1), [2.5, 97.5]),
            ],
            4,
        )

    pvals = np.array(
        [
            paired_p(x, y)
            for x, y in zip(
                take(alive, cases, p["action"]),
                take(alive, cases, p["rust"]),
                strict=True,
            )
        ]
    )
    delta = (take(alive, cases, p["rust"]) - take(alive, cases, p["action"])).mean(1)
    sig = (pvals < 0.05 / len(cases)) & (delta > 0)
    print(
        "confirmed cases/games",
        sig.sum(),
        len(set(p["ids"][cases[sig]])),
        "opposite",
        sum((pvals < 0.05 / len(cases)) & (delta < 0)),
    )
    for label, idx in [("peak", peak), ("first", first), ("firstdanger", firstdanger)]:
        if not len(idx):
            continue
        print(
            label, len(idx), "left", np.percentile(p["left"][idx], [0, 25, 50, 75, 100])
        )
        base = take(alive, idx, p["action"])
        for k, action in agents.items():
            d = action[idx]
            obs = take(alive, idx, action)
            assert np.isfinite(obs).all()
            print(
                k,
                "alive",
                round(obs.mean(), 4),
                "change",
                mean_ci((obs - base).mean(1)),
                "life",
                round(take(life, idx, action).mean(), 2),
                "discounted points",
                round(take(gains, idx, action).mean(), 2),
                "rust agrees",
                sum(d == p["rust"][idx]),
                "risk4",
                round(p["risk4"][idx, d].mean(), 4),
            )
        i = np.searchsorted(cases, idx)
        print(
            "better, tie, worse, sig",
            sum(delta[i] > 0),
            sum(delta[i] == 0),
            sum(delta[i] < 0),
            sig[i].sum(),
        )
        cnn = p["action"][idx]
        rust = p["rust"][idx]
        print(
            "prior favors rust",
            sum(p["prior"][idx, rust] > p["prior"][idx, cnn]),
            "mean priors",
            p["prior"][idx, cnn].mean(),
            p["prior"][idx, rust].mean(),
        )
        print(
            "visits to rust",
            np.percentile(p["visits"][idx, rust], [0, 25, 50, 75, 100]),
            "one sample",
            sum(p["visits"][idx, rust] == 1),
        )
    a = hindsight["index"]
    d = hindsight["action"]
    control = d == p["action"][a]
    ok = (hindsight["life"] == p["left"][a]) & ~hindsight["alive"]
    print("hindsight original replicated", sum(ok & control), "of", control.sum())
    verified = np.zeros(len(rows), bool)
    verified[a[ok & control]] = True
    for k, v in list(agents.items()) + [("any", None)]:
        m = verified[a] & hindsight["alive"] & ~control
        if v is not None:
            m &= d == v[a]
        print("hindsight saves", k, int(m.sum()), len(set(p["ids"][a[m]])))
    best4 = np.where(p["risk4"] < 0, np.inf, p["risk4"]).min(1)
    with open("games.csv", "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "seed",
                "moves",
                "disagreements",
                "first_disagreement",
                "first_10pp_risk",
                "peak_warning",
                "confirmed_rust_moves",
                "original_controls_matched",
                "rust_swaps_surviving_50",
            ]
        )
        for seed in np.unique(p["ids"]):
            steps = rows[p["ids"] == seed]
            other = steps[p["action"][steps] != p["rust"][steps]]
            game_danger = steps[
                p["risk4"][steps, p["action"][steps]] - best4[steps] >= 0.0999999
            ]
            saved = (
                (p["ids"][a] == seed)
                & verified[a]
                & hindsight["alive"]
                & ~control
                & (d == p["rust"][a])
            )
            confirmed = cases[sig & (p["ids"][cases] == seed)]
            out.writerow(
                [
                    seed,
                    len(steps),
                    len(other),
                    p["turn"][other[0]] + 1,
                    p["turn"][game_danger[0]] + 1 if len(game_danger) else "",
                    p["turn"][peak[p["ids"][peak] == seed][0]] + 1,
                    " ".join(map(str, p["turn"][confirmed] + 1)),
                    verified[steps].sum(),
                    " ".join(map(str, p["turn"][a[saved]] + 1)),
                ]
            )
    with open("cases.csv", "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "seed",
                "move",
                "moves_until_loss_inclusive",
                "peak",
                "first",
                "danger",
                "board",
                "hint_top",
                "original",
                "rust",
                "puct512",
                "puct1024",
                "rebatched256",
                "corrected",
                "raw_policy",
                "value",
                "survival",
                "rust_minus_original",
                "paired_p",
                "significant",
            ]
        )
        for j, i in enumerate(cases):
            out.writerow(
                [
                    p["ids"][i],
                    p["turn"][i] + 1,
                    p["left"][i],
                    int(i in peak),
                    int(i in first),
                    int(i in danger),
                    " ".join(str(tile(v)) for v in p["rows"][i, :16]),
                    tile(p["rows"][i, 16] + 1),
                    *[
                        DIR[agents[k][i]]
                        for k in (
                            "256",
                            "rust",
                            "512",
                            "1024",
                            "rerun256",
                            "corrected",
                            "prior",
                        )
                    ],
                    round(float(p["value"][i]), 2),
                    round(float(p["survival"][i]), 5),
                    round(delta[j], 5),
                    pvals[j],
                    int(sig[j]),
                ]
            )
    with open("actions.csv", "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "seed",
                "move",
                "direction",
                "prior",
                "risk1",
                "risk4",
                "screen_survival",
                "screen_gain",
                "visits256",
                "rerun_visits256",
                "q256",
                "visits512",
                "q512",
                "visits1024",
                "q1024",
                "survived",
                "draws",
                "mean_life",
                "discounted_points",
            ]
        )
        for j, i in enumerate(cases):
            for d in np.flatnonzero(p["rows"][i, 22:26] == 0):
                stats = []
                for n in [256, 512, 1024]:
                    v = roots[n]["visits"][i, d]
                    stats.extend(
                        [v, round(float(roots[n]["total"][i, d] / v), 2) if v else None]
                    )
                out.writerow(
                    [
                        p["ids"][i],
                        p["turn"][i] + 1,
                        DIR[d],
                        *[
                            round(float(x[i, d]), 6)
                            for x in [
                                p["prior"],
                                p["risk1"],
                                p["risk4"],
                                screen["survival"],
                                screen["gain"],
                            ]
                        ],
                        p["visits"][i, d],
                        *stats,
                        int(alive[j, d].sum()),
                        DRAWS,
                        round(life[j, d].mean(), 3),
                        round(gains[j, d].mean(), 2),
                    ]
                )
    order = np.argsort(-delta)
    for j in order[:6]:
        i = cases[j]
        print(
            "example",
            p["ids"][i],
            p["turn"][i] + 1,
            "left",
            p["left"][i],
            *[k + ":" + DIR[a[i]] for k, a in agents.items()],
            "successes",
            alive[j].sum(1),
            "p",
            pvals[j],
        )


if __name__ == "__main__":
    p = load()
    roots = {
        k: dict(np.load(f"root{k}.npz"))
        for k in (256, 512, 1024)
        if Path(f"root{k}.npz").exists()
    }
    screen = dict(np.load("screen.npz"))
    agents = {
        "256": p["action"],
        "rust": p["rust"],
        "prior": 3 - p["prior"][:, ::-1].argmax(1),
    }
    for n, r in roots.items():
        print(
            n,
            "identical 256 visits",
            np.all(r["visits"] == p["visits"], axis=1).sum(),
            "same action",
            sum(r["action"] == p["action"]),
        )
        agents["rerun256" if n == 256 else str(n)] = r["action"]
    if Path("corrected.npz").exists():
        agents["corrected"] = np.load("corrected.npz")["action"]
    game_stats(p, agents)
    if Path("fresh.npz").exists() and "corrected" in agents:
        review(
            p,
            agents,
            dict(np.load("fresh.npz")),
            dict(np.load("hindsight.npz")),
            screen,
            roots,
        )
