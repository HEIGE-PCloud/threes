"""Compare frozen swipe-line students with and without search on paired deals."""

import json
import time

import numpy as np

from . import architecture_trial as trial
from . import attention, efficiency_trial
from . import v1_eval as ev

PAIRS = (
    ("lines-targets", "correct", "Control A", "Prior correction"),
    ("score-weight", "quarter", "Control B", "¼ score weight"),
)


def describe(label, delta):
    mean, lo, hi = delta
    verdict = "ahead" if lo > 0 else "behind" if hi < 0 else "uncertain"
    return f"{label} {mean:+,.0f} points ({lo:+,.0f} to {hi:+,.0f}, {verdict})"


def run(a):
    a.output.mkdir(parents=True)
    started = time.time()
    total = a.games * len(PAIRS) * 4
    info = {
        "settings": {
            "study": a.study,
            "games": a.games,
            "game_seed": a.game_seed,
            "simulations": [0, 32],
            "discount": 0.995,
            "explore": False,
        },
        "results": {},
    }
    rows = info["results"]
    for pair_index, (folder, method, ref, label) in enumerate(PAIRS):
        path = a.output.parent / folder
        meta = json.loads((path / "screen.json").read_text())["settings"]
        if not meta["scratch_lines"] or meta["methods"] != ["visits", method]:
            raise ValueError("unexpected pair")
        if max(meta["game_seed"], a.game_seed) < min(
            meta["game_seed"] + meta["games"], a.game_seed + a.games
        ):
            raise ValueError("overlapping evaluation games")
        controls = {}
        for name, arm in ((ref, "visits"), (label, method)):
            model = attention.mixed(trial.load(path / f"{arm}-96000.npz", "lines"))
            for sims in (0, 32):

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
                if name == ref:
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
        describe(label, rows[f"{method}{i}-32"]["vs_control"])
        for i, (_, method, _, label) in enumerate(PAIRS)
    ]
    info["conclusion"] = (
        "At 32 simulations against each seed’s own control, "
        + " and ".join(parts)
        + "."
    )
    info["note"] = (
        "Paired 95% intervals measure variation over deals. The search column compares each model to its own greedy policy. Full 256-simulation self-play can produce a different ranking."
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
