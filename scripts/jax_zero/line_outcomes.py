"""Offline value targets and paired search with no score reward for challengers."""

import json
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import architecture_trial as trial
from . import attention, efficiency_trial, network, scale_trial, search
from . import line_replay_trial as replay
from . import line_search_trial as comparison
from . import v1_eval as ev

STEPS = (24000, 48000, 96000)
BUDGET = {"outcomes": 0, "outcome-screen": 32, "outcome-full": 256}
LABELS = {
    "score": "¼ score",
    "win": "Win only",
    "milestone": "Multi · milestones",
    "multi": "Multi · win",
}


def source(a, study, *, reuse_panel=False):
    directory = a.output.parent / study
    report = json.loads((directory / "screen.json").read_text())
    meta = report["settings"]
    if (
        json.loads((directory / "live.json").read_text())["phase"] != "Completed"
        or meta["study"] != study
        or meta["seed"] != a.seed
        or meta["steps"] != list(STEPS)
        or meta["batch"] != scale_trial.BATCH
    ):
        raise ValueError(f"incompatible source {study}")
    if reuse_panel:
        if (meta["game_seed"], meta["games"]) != (a.game_seed, a.games):
            raise ValueError("mismatched reference deals")
    else:
        comparison.independent(meta, a)
    return report


def paired_wins(games, reference):
    """Exact two-sided McNemar test, conditional on the discordant pairs."""
    if not np.array_equal(games[:, 0], reference[:, 0]):
        raise ValueError("unmatched game IDs")
    a, b = games[:, 3] == 15, reference[:, 3] == 15
    plus, minus = int((a & ~b).sum()), int((b & ~a).sum())
    n = plus + minus
    tail = sum(math.comb(n, k) for k in range(min(plus, minus) + 1))
    return {
        "only": plus,
        "control_only": minus,
        "p": min(1.0, (2 * tail) / (1 << n)),
        "delta_pp": 100 * (plus - minus) / len(games),
    }


@jax.jit
def held_out(weights, valid):
    def measure(rows):
        logits, y = network.forward(weights, rows[:, :26])
        win = rows[:, 30] == 15
        brier = jnp.square(jax.nn.sigmoid(y[:, 6]) - win)
        policy = -(jax.nn.log_softmax(logits) * rows[:, 26:30]).sum(1)
        return jnp.array([brier.mean(), policy.mean()])

    return jax.lax.map(measure, valid.reshape(-1, 1024, 34)).mean(0)


def fit(a, info, progress, control):
    (boards, other), edges, valid = replay.load(a.root, a.game_seed, a.games, progress)
    bounds = {str(k): v for k, v in edges.items()}
    if (
        bounds != control["settings"]["boundaries"]
        or len(valid) != control["settings"]["held"]
    ):
        raise ValueError("replay split changed")
    info["settings"].update(boundaries=bounds, held=len(valid))
    initial = scale_trial.initial(trial.init("lines", a.seed))
    key = jax.random.key(a.seed + 1)
    refs = {}

    def evaluate(arm, step, weights, seconds):
        model = attention.mixed(weights)
        brier, policy = np.asarray(held_out(model, valid))
        games = ev.play(model, 0, a.games, lambda *_: None, seed=a.game_seed)
        if arm == "score":
            refs[step] = games
        row = ev.summary(games)
        row.update(
            label=LABELS[arm] if arm != "multi" else "Multi",
            step=step,
            train_seconds=seconds,
            win_brier=float(brier),
            policy_loss=float(policy),
            vs_control=efficiency_trial.paired(games, refs[step]),
        )
        tag = f"{arm}-{step}"
        np.save(a.output / f"{tag}.npy", games)
        info["results"][tag] = row
        ev.save(a.output / "screen.json", info)
        print(tag, row["mean_score"], row["wins"], flush=True)

    for step in STEPS:
        progress("Evaluating saved control", method=LABELS["score"], step=step)
        tag = f"wideq-{step}"
        row = control["results"][tag]
        if (row["score_weight"], row["first"], row["last"], row["step"]) != (
            0.25,
            25,
            44,
            step,
        ):
            raise ValueError("wrong score control")
        weights = trial.load(a.output.parent / "weights" / f"{tag}.npz", "lines")
        evaluate("score", step, weights, row["train_seconds"])

    def block(state, arm):
        return jax.block_until_ready(
            scale_trial.block(
                state,
                boards,
                other,
                key,
                bf16=True,
                online=False,
                valid_rows=np.int32(edges[45] - edges[25]),
                row_start=np.int32(edges[25]),
                lr_scale=np.float32(1),
                outcome=arm,
            )
        )

    for i, arm in enumerate(("win", "multi")):
        offset = i * STEPS[-1]
        name = "Win only" if arm == "win" else "Multi"
        progress("Compiling training step", offset, method=name)
        block(initial, arm)
        state = initial
        seconds = 0.0
        for step in range(scale_trial.INTERVAL, STEPS[-1] + 1, scale_trial.INTERVAL):
            start = time.monotonic()
            state, stats = block(state, arm)
            seconds += time.monotonic() - start
            stats = np.asarray(stats)
            if not np.isfinite(stats).all() or int(state[-1]) != step:
                raise FloatingPointError(arm)
            progress(
                "Evaluating" if step in STEPS else "Training · Gen 25–44",
                offset + step,
                method=name,
                step=step,
                rate=step / seconds,
                loss=float(stats[:, 0].mean()),
            )
            if step in STEPS:
                trial.save(a.output / f"{arm}-{step}.npz", state[3])
                if step == STEPS[-1]:
                    trial.save(a.output / f"{arm}-state-{step}.npz", state)
                evaluate(arm, step, state[3], seconds)
    main = info["results"][f"multi-{STEPS[-1]}"]
    info.update(
        conclusion=f"At 96k updates, removing both score targets changed the multi-task policy’s mean by {replay.pair_text(main['vs_control'])} versus quarter weight.",
        note="Same initialization and Transformer visit targets. Both multi-task search rules share one policy. Win Brier loss measures probability error on held-out positions. Lower is better. Training times exclude compilation and evaluation.",
    )


def match(a, info, progress, budget):
    source(a, "outcomes")
    if budget == 256:
        source(a, "outcome-screen")
    rows = info["results"]
    for i, (arm, label) in enumerate(LABELS.items()):

        def report(sims, turn, done, count, offset=i * a.games, name=label):
            progress(f"{sims} simulations · move {turn:,}", offset + done, method=name)

        report(budget, 0, 0, a.games)
        folder = "weights" if arm == "score" else "outcomes"
        fit_name = {"score": "wideq", "milestone": "multi"}.get(arm, arm)
        path = a.output.parent / folder / f"{fit_name}-{STEPS[-1]}.npz"
        model = attention.mixed(trial.load(path, "lines"))
        if arm != "score":
            model = search.outcome_model(model, milestones=arm == "milestone")
        start = time.monotonic()
        games = ev.play(model, budget, a.games, report, seed=a.game_seed)
        row = ev.summary(games)
        row.update(label=label, elapsed=time.monotonic() - start)
        if arm == "score":
            control = games
        if arm == "milestone":
            milestone = games
        if arm == "multi":
            row["vs_milestone_wins"] = paired_wins(games, milestone)
            row["vs_milestone"] = efficiency_trial.paired(games, milestone)
        row.update(
            vs_control=efficiency_trial.paired(games, control),
            paired=paired_wins(games, control),
        )
        np.save(a.output / f"{arm}.npy", games)
        rows[arm] = row
        ev.save(a.output / "screen.json", info)
        print(arm, row["wins"], row["paired"], flush=True)
    pair = rows["multi"]["paired"]
    cross = rows["multi"]["vs_milestone_wins"]
    info.update(
        conclusion=(
            f"Multi-task win search won {rows['multi']['wins']} of {a.games:,} games versus {rows['score']['wins']} for quarter weight. "
            f"Difference {pair['delta_pp']:+.2f} percentage points, paired p = {pair['p']:.3g}."
        ),
        note=(
            f"Using the same weights, win search won {cross['only']} deals that milestone search lost and lost {cross['control_only']} that milestone search won. "
            "Only the 256-simulation multi-task win comparison against quarter is primary. Other comparisons are exploratory. Timings include compilation. One fit per model."
        ),
    )


BONUS_SCALES = {"base": 1.0, "quarter": 0.25, "sixteenth": 0.0625, "fourfold": 4.0}


def calibrate(a, info, progress):
    """Cross exploration bonuses and utilities with one fixed policy."""
    source(a, "outcomes")
    source(a, "outcome-screen")
    model = attention.mixed(
        trial.load(a.output.parent / "outcomes" / "multi-96000.npz", "lines")
    )
    panels = {}
    rows = info["results"]
    info["settings"]["bonus_scales"] = BONUS_SCALES
    for scale, factor in BONUS_SCALES.items():
        for arm in ("milestone", "win"):
            tag = f"{arm}-{scale}"
            bonus = search.PUCT * factor
            label = "Milestones" if arm == "milestone" else "Win"

            def report(_, turn, done, count, name=label, c=bonus):
                progress(
                    f"{name} · bonus {c:g} · move {turn:,}", len(rows) * count + done
                )

            report(32, 0, 0, a.games)
            net = search.outcome_model(
                model, milestones=arm == "milestone", exploration=bonus
            )
            start = time.monotonic()
            games = ev.play(net, 32, a.games, report, seed=a.game_seed)
            panels[tag] = games
            row = ev.summary(games)
            row.update(
                label=label,
                bonus=bonus,
                elapsed=time.monotonic() - start,
                vs_control=efficiency_trial.paired(games, panels["milestone-base"]),
                vs_default=efficiency_trial.paired(games, panels[f"{arm}-base"]),
                vs_milestone=efficiency_trial.paired(
                    games, panels[f"milestone-{scale}"]
                ),
            )
            np.save(a.output / f"{tag}.npy", games)
            rows[tag] = row
            ev.save(a.output / "screen.json", info)
            print(tag, row["mean_score"], row["vs_control"], flush=True)
    pair = rows["milestone-quarter"]
    info.update(
        conclusion=f"Cutting the exploration bonus to a quarter changed the mean score of milestone search by {replay.pair_text(pair['vs_control'])}.",
        note=f"For win search, the same change shifted the mean by {replay.pair_text(rows['win-quarter']['vs_default'])}. All variants share one checkpoint. The other settings are exploratory.",
    )


def run(a):
    sweep = a.study == "outcome-puct"
    budget = 32 if sweep else BUDGET[a.study]
    control = source(a, "weights")
    a.output.mkdir(parents=True)
    started = time.time()
    total = len(LABELS) * a.games if budget else 2 * STEPS[-1]
    if sweep:
        total = 2 * len(BONUS_SCALES) * a.games

    def progress(phase, done=0, **extra):
        ev.save(
            a.output / "live.json",
            dict(
                started=started,
                time=time.time(),
                phase=phase,
                done=done,
                total=total,
                unit="games" if budget else "updates",
                **extra,
            ),
        )

    progress("Verifying inputs")
    info = {
        "settings": {
            "study": a.study,
            "seed": a.seed,
            "game_seed": a.game_seed,
            "games": a.games,
            "steps": STEPS,
            "batch": scale_trial.BATCH,
            "simulations": budget,
            "explore": False,
            "outcome_discount": 1.0,
            "score_discount": 0.995,
            "milestone_weights": [1, 2, 4, 8],
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
        },
        "results": {},
    }
    if sweep:
        calibrate(a, info, progress)
    elif budget:
        match(a, info, progress, budget)
    else:
        fit(a, info, progress, control)
    ev.save(a.output / "screen.json", info)
    progress("Completed", total)
