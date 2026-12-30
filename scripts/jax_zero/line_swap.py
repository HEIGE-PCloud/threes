"""Cross two frozen networks' predictions to separate search effects."""

import json
import time

import numpy as np

from . import architecture_trial as trial
from . import attention, efficiency_trial, network
from . import v1_eval as ev
from .lab_contrasts import contrast

NAMES = {
    "ff": "Full · Full",
    "qf": "¼ · Full",
    "fq": "Full · ¼",
    "qq": "¼ · ¼",
}


def effects(games):
    ff, qf, fq, qq = (games[k] for k in NAMES)
    for panel in (qf, fq, qq):
        np.testing.assert_array_equal(panel[:, 0], ff[:, 0])
    dp = qf[:, 2] - ff[:, 2]
    dv = fq[:, 2] - ff[:, 2]
    combined = qq[:, 2] - ff[:, 2]
    interaction = combined - dp - dv
    return {
        "policy_at_full_value": contrast(dp),
        "value_at_full_policy": contrast(dv),
        "policy_at_quarter_value": contrast(combined - dv),
        "value_at_quarter_policy": contrast(combined - dp),
        "interaction": contrast(interaction),
        "combined": contrast(combined),
    }


def run(a):
    source = a.output.parent / "score-weight"
    old = a.output.parent / "line-search"
    training = json.loads((source / "screen.json").read_text())["settings"]
    search = json.loads((old / "screen.json").read_text())
    meta = search["settings"]
    if (
        meta["study"] != "policy-search"
        or meta["game_seed"] != a.game_seed
        or meta["games"] != a.games
        or meta["explore"]
        or meta["discount"] != 0.995
        or json.loads((old / "live.json").read_text())["phase"] != "Completed"
    ):
        raise ValueError("incorrect source evaluation")
    models = {}
    games = {}
    for key, arm in (("f", "visits"), ("q", "quarter")):
        tag = f"{arm}1-32"
        ref = search["results"][tag]
        x = np.load(old / f"{tag}.npy", allow_pickle=False)
        np.testing.assert_array_equal(
            x[:, 0], np.arange(a.game_seed, a.game_seed + a.games)
        )
        if (
            ref["source"] != source.name
            or ref["training_seed"] != training["seed"]
            or ref["mean_score"] != ev.summary(x)["mean_score"]
        ):
            raise ValueError("mismatched original policies")
        games[key + key] = x
        models[key] = attention.mixed(trial.load(source / f"{arm}-96000.npz", "lines"))

    a.output.mkdir(parents=True)
    started = time.time()
    total = 2 * a.games
    info = {
        "settings": {
            "study": a.study,
            "training_seed": training["seed"],
            "game_seed": a.game_seed,
            "games": a.games,
            "simulations": 32,
            "reused_controls": "11",
            "explore": False,
            "discount": 0.995,
        },
        "results": {},
    }

    def progress(phase, done):
        ev.save(
            a.output / "live.json",
            {
                "started": started,
                "time": time.time(),
                "phase": phase,
                "unit": "new games",
                "done": done,
                "total": total,
            },
        )

    progress("Checking paired games", 0)
    completed = 0
    for key, label in NAMES.items():
        if key not in games:

            def report(_, turn, done, count, label=label, base=completed):
                progress(f"Policy · value {label} · turn {turn:,}", base + done)

            report(32, 0, 0, a.games)
            model = network.SplitPrediction(models[key[0]], models[key[1]])
            games[key] = ev.play(model, 32, a.games, report, seed=a.game_seed)
            completed += a.games
            np.save(a.output / f"{key}.npy", games[key])
        row = ev.summary(games[key])
        row.update(
            label=label, vs_control=efficiency_trial.paired(games[key], games["ff"])
        )
        info["results"][key] = row
        print(key, row["mean_score"], row["vs_control"], flush=True)
        ev.save(a.output / "screen.json", info)
    e = info["effects"] = effects(games)
    info["conclusion"] = (
        f"At 32 simulations, switching only the policy to quarter weight changed mean by {e['policy_at_full_value'][0]:+,.0f} points. "
        f"Switching only the value changed it by {e['value_at_full_policy'][0]:+,.0f}. "
        f"Switching both changed it by {e['combined'][0]:+,.0f}."
    )
    mean, lo, hi = e["interaction"]
    info["note"] = (
        f"The interaction between the two changes was {mean:+,.0f} points "
        f"(paired 95% interval {lo:+,.0f} to {hi:+,.0f}). "
        "All four use the same deals. The two original models reuse experiment 11. "
        "Crossed models run two networks at each leaf and are for diagnosis only."
    )
    ev.save(a.output / "screen.json", info)
    progress("Completed", total)
