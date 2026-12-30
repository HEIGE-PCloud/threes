"""Paired offline tests before a swipe-line pilot. No online updates."""

import json
import time

import jax
import numpy as np

from . import architecture_trial as trial
from . import attention, efficiency, efficiency_trial, line_speed, scale_trial, search
from . import line_outcomes as outcomes
from . import line_replay_trial as replay
from . import line_search_trial as comparisons
from . import v1_eval as ev

TILES = {
    "base": ("Default", (1, 2, 4, 8)),
    "equal": ("Equal", (1, 1, 1, 1)),
    "score": ("Tripling", (1, 3, 9, 27)),
    "linear": ("Linear", (1, 2, 3, 4)),
    "early": ("Start at 384", (1, 2, 4, 8, 16, 32)),
}
BUDGETS = {
    "full": ("256", 256, "baseline"),
    "half": ("128", 128, "baseline"),
    "short": ("64", 64, "baseline"),
    "adaptive": ("64 → 256", 256, "adaptive"),
}


def difference(row, ref):
    delta, lo, hi = row["vs_control"]
    if lo <= 0 <= hi:
        return "No clear difference in mean score."
    return (
        "Yes. Mean score rose " if lo > 0 else "No. Mean score fell "
    ) + f"{abs(delta) / ref['mean_score']:.1%}."


def checkpoint(a, arm="multi"):
    path = a.output.parent / ("weights" if arm == "wideq" else "outcomes")
    return attention.mixed(trial.load(path / f"{arm}-96000.npz", "lines"))


def restore(a):
    initial = scale_trial.initial(trial.init("lines", a.seed))
    state = trial.restore(
        a.output.parent / "outcomes" / "multi-state-96000.npz", initial
    )
    if int(state[-1]) != 96000:
        raise ValueError("wrong starting age")
    return state


class Study:
    def __init__(self, a):
        self.a = a
        self.started = time.time()
        self.rows = {}
        self.settings = {
            "study": a.study,
            "seed": a.seed,
            "games": a.games,
            "game_seed": a.game_seed,
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
        }
        self.info = {"settings": self.settings, "results": self.rows}
        a.output.mkdir(parents=True)
        self.progress("Checking inputs")

    def progress(self, phase, done=0, total=0, unit="games", **extra):
        ev.save(
            self.a.output / "live.json",
            {
                "started": self.started,
                "time": time.time(),
                "phase": phase,
                "unit": unit,
                "done": done,
                "total": total,
                **extra,
            },
        )

    def play(
        self,
        model,
        sims,
        label,
        offset,
        total,
        *,
        tree="baseline",
        count=None,
        seed=None,
    ):
        def report(_, turn, done, n):
            self.progress(
                f"{label} · {sims} simulations · move {turn:,}", offset + done, total
            )

        report(sims, 0, 0, 0)
        return ev.play(
            model,
            sims,
            count or self.a.games,
            report,
            seed=seed or self.a.game_seed,
            tree=tree,
        )

    def record(self, key, label, games, ref, **extra):
        row = ev.summary(games)
        row.update(label=label, vs_control=efficiency_trial.paired(games, ref), **extra)
        self.rows[key] = row
        np.save(self.a.output / f"{key}.npy", games)
        ev.save(self.a.output / "screen.json", self.info)
        print(key, row["mean_score"], row["vs_control"], flush=True)

    def finish(self, short, conclusion, note, total, unit="games"):
        self.info.update(short_answer=short, conclusion=conclusion, note=note)
        ev.save(self.a.output / "screen.json", self.info)
        self.progress("Completed", total, total, unit)


def tile_arms(a):
    if a.study == "tile-weights":
        return 32, list(TILES)
    folder = a.output.parent / "tile-weights"
    report = json.loads((folder / "screen.json").read_text())
    meta = report["settings"]
    if (
        json.loads((folder / "live.json").read_text())["phase"] != "Completed"
        or meta["study"] != "tile-weights"
        or meta["seed"] != a.seed
        or meta["simulations"] != 32
        or set(report["results"]) != set(TILES)
    ):
        raise ValueError("unfinished tile comparison")
    comparisons.independent(meta, a)
    best = max(list(TILES)[1:], key=lambda k: report["results"][k]["mean_score"])
    return 256, ["base", best]


def tiles(s):
    a = s.a
    sims, arms = tile_arms(a)
    s.settings.update(
        simulations=sims, arms=arms, weights={k: TILES[k][1] for k in arms}
    )
    model = checkpoint(a)
    total = len(arms) * a.games
    for i, arm in enumerate(arms):
        label, values = TILES[arm]
        games = s.play(
            search.outcome_model(model, utility=values), sims, label, i * a.games, total
        )
        if i == 0:
            ref = games
        s.record(arm, label, games, ref, simulations=sims)
    challenger = max(arms[1:], key=lambda k: s.rows[k]["mean_score"])
    row = s.rows[challenger]
    answer = difference(row, s.rows["base"])
    if len(arms) > 2:
        answer = f"{row['label']} led the alternatives. " + answer
    s.finish(
        answer,
        f"{row['label']} versus default at {sims} simulations changed mean score by {replay.pair_text(row['vs_control'])}.",
        "The weights were screened on these same deals. Confirm on independent deals at 256 simulations."
        if sims == 32
        else "The alternative was selected using only the 32-simulation panel. One frozen model. No further training.",
        total,
    )


def crossed(s):
    a = s.a
    model = search.outcome_model(checkpoint(a, "wideq"), milestones=True)
    screens = [("outcome-screen", 32), ("outcome-full", 256)]
    sources = []
    for folder, budget in screens:
        path = a.output.parent / folder
        info = outcomes.source(a, folder)
        meta = info["settings"]
        if (
            meta["simulations"] != budget
            or meta["explore"]
            or meta["milestone_weights"] != [1, 2, 4, 8]
        ):
            raise ValueError("unexpected reference")
        sources.append((path, meta, info["results"]))
    total = sum(m["games"] for _, m, _ in sources)
    s.settings.update(
        panels=[
            {k: m[k] for k in ("games", "game_seed", "simulations")}
            for _, m, _ in sources
        ]
    )
    # The two panels intentionally reuse experiments 23 and 24.
    del s.settings["game_seed"], s.settings["games"]
    offset = 0
    for path, meta, rows in sources:
        sims, n, seed = meta["simulations"], meta["games"], meta["game_seed"]

        def original(key, path=path, seed=seed, n=n, rows=rows):
            games = np.load(path / f"{key}.npy", allow_pickle=False)
            np.testing.assert_array_equal(games[:, 0], np.arange(seed, seed + n))
            if ev.summary(games)["mean_score"] != rows[key]["mean_score"]:
                raise ValueError("original panel mismatch")
            return games

        ref, student = original("score"), original("milestone")
        swap = s.play(
            model, sims, "Quarter · milestones", offset, total, count=n, seed=seed
        )
        offset += n
        s.record(f"score-{sims}", "Quarter · score", ref, ref, simulations=sims)
        s.record(f"swap-{sims}", "Quarter · milestones", swap, ref, simulations=sims)
        s.record(
            f"multi-{sims}",
            "Multi · milestones",
            student,
            ref,
            simulations=sims,
            vs_swap=efficiency_trial.paired(student, swap),
        )
    row = s.rows["swap-256"]
    s.finish(
        difference(row, s.rows["score-256"]),
        f"At 256 simulations, switching just quarter’s search objective changed the mean by {replay.pair_text(row['vs_control'])}.",
        f"With milestone search fixed, removing score supervision changed the mean by {replay.pair_text(s.rows['multi-256']['vs_swap'])}. Original deals and results from 23 and 24. Only the crossed combination is new.",
        total,
    )


def budgets(s):
    a = s.a
    model = search.outcome_model(checkpoint(a), milestones=True)
    s.settings.update(
        budgets=BUDGETS,
        explore_games=False,
        timing_batch=line_speed.BATCH,
        timing_rounds=line_speed.ROUNDS,
        explore_timing=True,
    )
    total = len(BUDGETS) * a.games
    s.progress("Timing warmed searches", 0, total)
    states, keys, _ = efficiency.panel(a.root / "gen-0048", line_speed.BATCH, a.seed)
    timed = {}
    for k, (_, sims, tree) in BUDGETS.items():
        fn = jax.jit(efficiency.policy(tree, sims, True))
        _, (result, full) = efficiency.elapsed(fn, (model, states, keys), 1)
        expected = np.where(np.asarray(full), sims, 64)
        np.testing.assert_array_equal(np.asarray(result.visits).sum(1), expected)
        timed[k] = (fn, [])
    for i in range(line_speed.ROUNDS):
        for k in line_speed.order(list(BUDGETS), i):
            fn, times = timed[k]
            seconds, _ = efficiency.elapsed(fn, (model, states, keys), 1)
            times.append(seconds)
    for i, (k, (name, sims, tree)) in enumerate(BUDGETS.items()):
        games = s.play(model, sims, name, i * a.games, total, tree=tree)
        if not i:
            ref = games
        times = timed[k][1]
        s.record(
            k,
            name,
            games,
            ref,
            timings=times,
            positions_per_second=float(line_speed.BATCH / np.median(times)),
            speedup=float(np.median(np.array(timed["full"][1]) / times)),
        )
    row = s.rows["adaptive"]
    s.finish(
        difference(row, s.rows["full"]),
        f"Adaptive versus fixed 256 changed the mean by {replay.pair_text(row['vs_control'])} at {row['speedup']:.2f}× search throughput.",
        "Timing uses eight warm rounds with root exploration on the same 8,192 positions. Gameplay uses paired deals without noise. Adaptive search extends a quarter of lanes with close votes. A small difference does not establish equivalence.",
        total,
    )


def run(a):
    outcomes.source(a, "outcomes")
    s = Study(a)
    if a.study in ("tile-weights", "tile-confirm"):
        tiles(s)
    elif a.study == "tile-control":
        crossed(s)
    elif a.study == "play-budget":
        budgets(s)
    else:
        from . import line_students

        {
            "update-grid": line_students.grid,
            "recency": line_students.grid,
            "visit-budget": line_students.distill,
        }[a.study](s)
