"""Test a frozen allocation rule separately on learning and on gameplay."""

import json

import jax
import numpy as np

from . import architecture_trial as trial
from . import (
    attention,
    efficiency_trial,
    line_actor,
    scale_trial,
    training_search,
    v1,
    v1_metrics,
)
from . import line_prepare as prep
from . import line_replay_trial as replay
from . import line_students as students

CHECKPOINT = {
    "wideq-96000.npz": "78aca098bfbd8e47968bad6a10c84e714eb86ea0bf6fe8921111cbfa28995fff",
    "wideq-state-96000.npz": "bc35715fd70d6c93503152e8897a7fc05142097f9c76ebbcf0fc5d0e8215e650",
}
STEPS = (1000, 4000)


def inputs(s):
    folder = s.a.output.parent
    report = folder / "routing-time" / "screen.json"
    meta = json.loads(report.read_text())
    if (
        meta["settings"]["seed"] != 11438
        or meta["settings"]["study"] != "routing-time"
        or meta["settings"]["check"] != [47, 48]
        or meta["settings"]["calibration"] != [45, 46]
        or any(v1.digest(folder / "weights" / k) != h for k, h in CHECKPOINT.items())
    ):
        raise ValueError("unexpected teacher or routing experiment")
    plan = line_actor.prepare(s.a.output, report=report, variant="direct768")
    if plan.direct != 3 or plan.mode != "learned":
        raise ValueError("expected the learned 256 to 768 extension")
    initial = trial.restore(
        folder / "weights" / "wideq-state-96000.npz",
        scale_trial.initial(trial.init("lines", 0)),
    )
    if int(initial[-1]) != 96000:
        raise ValueError("wrong starting age")
    saved = trial.load(folder / "weights" / "wideq-96000.npz", "lines")
    for x, y in zip(jax.tree.leaves(initial[3]), jax.tree.leaves(saved), strict=True):
        np.testing.assert_array_equal(x, y)
    s.settings.update(
        teacher="wideq-96000",
        milestones=line_actor.UTILITY,
        rule="direct768",
        routing_seed=11438,
        time_ratio=meta["results"]["direct768"]["time_ratio"],
        primary="Learned extension vs fixed 512",
        native_comparison="Vote drift vs learned extension",
    )
    arms = {
        "fixed": ("Fixed 512", 512, "baseline"),
        "adaptive": ("Learned", 256, plan),
        "drift": ("Vote drift", 256, training_search.Plan("drift", direct=3)),
        "policy": ("Policy uncertainty", 256, training_search.Plan("policy", direct=3)),
        "base": ("Fixed 256", 256, "baseline"),
    }
    s.settings["plans"] = {
        k: tree.settings(students.PANEL, n)
        for k, (_, n, tree) in arms.items()
        if tree != "baseline"
    }
    return initial, line_actor.model(saved), arms


def play(s, teacher, arms):
    """Paired test with a fixed model. Never feed these deals back into replay."""
    total = len(arms) * s.a.games
    learned = None
    for i, (arm, (name, sims, tree)) in enumerate(arms.items()):
        label = name if tree == "baseline" else f"{name} to 768 · base"
        games = s.play(teacher, sims, label, i * s.a.games, total, tree=tree)
        if i == 0:
            ref = games
        if arm == "adaptive":
            learned = games
        s.record(
            arm,
            name,
            games,
            ref,
            simulations=384 if tree != "baseline" else sims,
            vs_learned=efficiency_trial.paired(games, learned)
            if learned is not None
            else None,
        )
    row = s.rows["adaptive"]
    s.finish(
        prep.difference(row, s.rows["fixed"]),
        f"Learned versus fixed 512 changed mean score by {replay.pair_text(row['vs_control'])}. "
        f"Vote drift versus learned changed it by {replay.pair_text(s.rows['drift']['vs_learned'])}.",
        "One frozen Quarter model with milestone search. Paired deals use no exploration. "
        "The allocation depends on the other live games. Experiment 39 measured GPU cost separately with 8,192 lanes.",
        total,
    )


def distill(s, initial, teacher, arms):
    """Only the teacher visits differ. Pair student samples and evaluation deals."""
    a = s.a
    total = len(arms) * STEPS[-1]
    s.settings.update(
        train_positions=students.TRAIN_PANELS * students.PANEL,
        train_generations=[45, 46, 47, 48],
        held=students.HELD_PANELS * students.PANEL,
        held_generations=[41, 42, 43, 44],
        held_simulations=2048,
        updates=STEPS,
        batch=scale_trial.BATCH,
        lr=6.4e-5,
        train_exploration=True,
        held_exploration=False,
    )
    train, labels = students.relabel(s, teacher, False, arms=arms)
    # Separate from the games used to fit AND check the allocator in 38/39.
    held, targets = students.relabel(s, teacher, True, first=41, reference=2048)
    boards = jax.device_put(train[:, :16].astype("uint8"))

    def metrics(net):
        p = np.asarray(students.priors(net, held[:, :26]))
        return v1_metrics.compare(p, targets["held"])

    model = attention.mixed(initial[3])
    start = students.greedy(model, a)
    s.record("start", "Starting policy", start, start, imitation=metrics(model), step=0)
    controls, learned = {}, {}
    for i, (arm, (name, _, _)) in enumerate(arms.items()):
        other = train[:, 16:].copy()
        other[:, 10:14] = labels[arm]
        other[:, 14:] = 0
        other = jax.device_put(other)
        state, elapsed, previous = initial, 0.0, 0
        for step in STEPS:
            state, sec = students.fit(
                s,
                state,
                boards,
                other,
                jax.random.key(a.seed + 1),
                0,
                len(train),
                step - previous,
                4,
                "policy",
                i * STEPS[-1] + previous,
                total,
                name,
            )
            previous, elapsed = step, elapsed + sec
            tag = f"{arm}-{step}"
            trial.save(a.output / f"{tag}.npz", state[3])
            net = attention.mixed(state[3])
            games = students.greedy(net, a)
            if arm == "fixed":
                controls[step] = games
            if arm == "adaptive":
                learned[step] = games
            s.record(
                tag,
                name,
                games,
                controls[step],
                train_seconds=elapsed,
                step=step,
                imitation=metrics(net),
                label_seconds=s.settings["label_seconds_per_panel"][arm],
                vs_start=efficiency_trial.paired(games, start),
                vs_learned=efficiency_trial.paired(games, learned[step])
                if step in learned
                else None,
            )
    last = STEPS[-1]
    row = s.rows[f"adaptive-{last}"]
    s.finish(
        prep.difference(row, s.rows[f"fixed-{last}"]),
        f"After {last:,} policy updates, learned versus fixed 512 labels changed greedy mean by {replay.pair_text(row['vs_control'])}. "
        f"Vote drift versus learned changed it by {replay.pair_text(s.rows[f'drift-{last}']['vs_learned'])}.",
        "All students resumed the same Quarter Adam and EMA state. The first checkpoint is an early diagnostic. "
        "Agreement uses independent held-out games with 2,048 visits. Mean score uses new paired deals without search. "
        "This isolates policy learning on recorded positions and does not measure an online cycle.",
        total,
        "updates",
    )


def run(a):
    s = prep.Study(a)
    initial, teacher, arms = inputs(s)
    if a.study == "routing-play":
        s.settings.update(explore=False, lanes=a.games)
        play(s, teacher, arms)
    else:
        distill(s, initial, teacher, arms)
