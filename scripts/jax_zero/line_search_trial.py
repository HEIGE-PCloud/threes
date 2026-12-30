"""Compare frozen swipe-line students with and without search on paired deals."""

import json
import time

import numpy as np

from . import architecture_trial as trial
from . import attention, efficiency_trial, line_model
from . import line_replay_trial as replay
from . import v1_eval as ev

PAIRS = (
    ("lines-targets", "correct", "Control A", "Prior correction"),
    ("score-weight", "quarter", "Control B", "¼ score weight"),
)
CAPACITY = {
    "base": ("base", 96000),
    "deep": ("deep", 96000),
    "halfdeep": ("deep", 48000),
    "shallow": ("shallow", 96000),
}


def describe(label, delta):
    mean, lo, hi = delta
    verdict = "ahead" if lo > 0 else "behind" if hi < 0 else "uncertain"
    return f"{label} {mean:+,.0f} points ({lo:+,.0f} to {hi:+,.0f}, {verdict})"


def independent(meta, a):
    if max(meta["game_seed"], a.game_seed) < min(
        meta["game_seed"] + meta["games"], a.game_seed + a.games
    ):
        raise ValueError("overlapping evaluation games")


def plan(a):
    if a.study == "depth-search":
        arms = [
            (f"{replay.DEPTH[model]} passes · {step // 1000}k", arm)
            for arm, (model, step) in CAPACITY.items()
        ]
        return 256, [("capacity", arms)]
    if a.study == "policy-search":
        return 32, [
            (folder, [(ref, "visits"), (label, method)])
            for folder, method, ref, label in PAIRS
        ]
    names = list(replay.MULTIPLIERS)
    budget = 32
    if a.study == "full-search":
        budget = 256
        screen = a.output.parent / "weight-search"
        report = json.loads((screen / "screen.json").read_text())
        if (
            json.loads((screen / "live.json").read_text())["phase"] != "Completed"
            or report["settings"]["study"] != "weight-search"
        ):
            raise ValueError("unfinished search screen")
        independent(report["settings"], a)
        # Choose the strongest alternative on 32-simulation games only,
        # then test it against the prespecified quarter control on new deals.
        best = max(names[1:], key=lambda n: report["results"][f"{n}0-32"]["mean_score"])
        names = [names[0], best]
    return budget, [("weights", [(replay.ARM_NAMES[n], n) for n in names])]


def checkpoint(path, arm, report):
    if path.name != "capacity":
        return trial.load(path / f"{arm}-96000.npz", "lines")
    model, step = CAPACITY[arm]
    tag = f"{model}-{step}"
    row = report["results"][tag]
    depth = replay.DEPTH[model]
    if (row["depth"], row["step"], row["score_weight"]) != (depth, step, 0.25):
        raise ValueError("unexpected capacity checkpoint")
    return trial.restore(path / f"{tag}.npz", line_model.initialize(0, depth=depth))


def run(a):
    budget, groups = plan(a)
    a.output.mkdir(parents=True)
    started = time.time()
    total = a.games * sum(len(arms) for _, arms in groups) * 2
    info = {
        "settings": {
            "study": a.study,
            "games": a.games,
            "game_seed": a.game_seed,
            "simulations": [0, budget],
            "groups": groups,
            "discount": 0.995,
            "explore": False,
        },
        "results": {},
    }
    rows = info["results"]
    for pair_index, (folder, arms) in enumerate(groups):
        path = a.output.parent / folder
        training = json.loads((path / "screen.json").read_text())
        meta = training["settings"]
        if a.study == "policy-search":
            if not meta["scratch_lines"] or meta["methods"] != [n for _, n in arms]:
                raise ValueError("unexpected pair")
        elif (
            meta["study"] != folder
            or meta["arms"]
            != list(replay.DEPTH if folder == "capacity" else replay.MULTIPLIERS)
            or json.loads((path / "live.json").read_text())["phase"] != "Completed"
        ):
            raise ValueError("unexpected training screen")
        independent(meta, a)
        controls = {}
        for name, arm in arms:
            model = attention.mixed(checkpoint(path, arm, training))
            for sims in (0, budget):

                def report(_, turn, done, count, name=name, sims=sims):
                    ev.save(
                        a.output / "live.json",
                        {
                            "started": started,
                            "time": time.time(),
                            "unit": "games",
                            "phase": f"{name} · {sims} simulations · turn {turn:,}",
                            "done": len(rows) * count + done,
                            "total": total,
                        },
                    )

                report(sims, 0, 0, a.games)
                before = time.monotonic()
                games = ev.play(model, sims, a.games, report, seed=a.game_seed)
                elapsed = time.monotonic() - before
                if arm == arms[0][1]:
                    controls[sims] = games
                if not sims:
                    greedy = games
                tag = f"{arm}{pair_index}-{sims}"
                row = ev.summary(games)
                row.update(
                    label=name,
                    simulations=sims,
                    elapsed=elapsed,
                    source=folder,
                    training_seed=meta["seed"],
                    vs_control=efficiency_trial.paired(games, controls[sims]),
                    vs_greedy=efficiency_trial.paired(games, greedy),
                )
                rows[tag] = row
                np.save(a.output / f"{tag}.npy", games)
                ev.save(a.output / "screen.json", info)
                print(
                    tag,
                    row["mean_score"],
                    row["vs_control"],
                    row["vs_greedy"],
                    flush=True,
                )
    parts = [
        describe(label, rows[f"{method}{i}-{budget}"]["vs_control"])
        for i, (_, arms) in enumerate(groups)
        for label, method in arms[1:]
    ]
    ref = "each seed’s own control" if a.study == "policy-search" else "quarter weight"
    if a.study == "depth-search":
        ref = "three passes at 96k updates"
    info["conclusion"] = (
        f"At {budget} simulations against {ref}, " + ", ".join(parts) + "."
    )
    info["note"] = (
        "Paired 95% intervals measure variation over deals. The search column compares each model to its own greedy policy. Self-play with exploration can produce a different ranking."
    )
    if a.study == "depth-search":
        info["note"] = (
            "The primary comparison uses six versus three passes at 96k updates. "
            "The six-pass 48k checkpoint took about 12% less training time than the three-pass control. "
            "Search uses equal simulation counts. See experiment 20 for inference cost. "
            "Paired intervals cover deal variation for these fixed models."
        )
    ev.save(a.output / "screen.json", info)
    ev.save(
        a.output / "live.json",
        {
            "started": started,
            "time": time.time(),
            "unit": "games",
            "phase": "Completed",
            "done": total,
            "total": total,
        },
    )
