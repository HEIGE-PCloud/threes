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
from . import line_search_trial as comparison
from . import line_students as students

CHECKPOINT = {
    "wideq-96000.npz": "78aca098bfbd8e47968bad6a10c84e714eb86ea0bf6fe8921111cbfa28995fff",
    "wideq-state-96000.npz": "bc35715fd70d6c93503152e8897a7fc05142097f9c76ebbcf0fc5d0e8215e650",
}
STEPS = (1000, 4000)

# Verified Mac archive of the final students in experiment 40.
STUDENTS = {
    "fixed": "6a56a879f2d68c24e3d91dea1973ba140dfa95ddf42272a5ce9a6d03466d9975",
    "adaptive": "39c21fe1bc28c5b69adfb8568ac6f4fb70edc807f1467639c3f24bc77f79a14b",
    "drift": "297a252068b25c180eba86715fa0cf596676e19433b47070b2b6368edc7cd4ab",
    "policy": "8edbfdb9ef53992ebefb28bafa4bcdd89f2d11d67c80aa7ff59761a40aa32125",
    "base": "b0e0b7c4eb59eeb529b6181c340bdf0c00fc18f19de209cca8dfc3b13fed88dd",
}


def confirm(s):
    """New deals, unchanged fits. Keep the primary comparison from 40."""
    folder = s.a.output.parent / "routing-student"
    report = v1.read(folder / "screen.json")
    meta = report["settings"]
    if (
        meta["study"] != "routing-student"
        or meta["seed"] != 11440
        or v1.read(folder / "live.json")["phase"] != "Completed"
    ):
        raise ValueError("missing original student panel")
    comparison.independent(meta, s.a)
    s.settings.update(source=meta["study"], updates=4000, simulations=0)
    total = len(STUDENTS) * s.a.games
    learned = None
    for i, (arm, checksum) in enumerate(STUDENTS.items()):
        tag = f"{arm}-4000"
        path = folder / f"{tag}.npz"
        if v1.digest(path) != checksum:
            raise ValueError("student checkpoint changed")
        net = attention.mixed(trial.load(path, "lines"))
        name = report["results"][tag]["label"]
        games = s.play(net, 0, name, i * s.a.games, total)
        if arm == "fixed":
            ref = games
        if arm == "adaptive":
            learned = games
        s.record(
            arm,
            name,
            games,
            ref,
            simulations=0,
            vs_learned=efficiency_trial.paired(games, learned)
            if learned is not None
            else None,
        )
    row = s.rows["adaptive"]
    s.finish(
        prep.difference(row, s.rows["fixed"]),
        f"On fresh deals the learned student versus fixed 512 changed mean score by {replay.pair_text(row['vs_control'])}.",
        "The five students are the exact 4k checkpoints from 40, evaluated without search. The interval covers deal variation only.",
        total,
    )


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
    breadth = a.study == "routing-breadth"
    if breadth:
        arms = {k: arms[k] for k in ("fixed", "adaptive", "base")}
        s.settings.update(
            primary="Double the positions at fixed 256 vs fixed 512",
            extra_positions=students.TRAIN_PANELS * students.PANEL,
            plans={"adaptive": s.settings["plans"]["adaptive"]},
        )
        del s.settings["native_comparison"]
        arms["wide"] = ("Fixed 256 · 2× data", 256, "baseline")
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
    if breadth:
        shared = {k: v for k, v in arms.items() if k != "wide"}
        train, labels = students.relabel(s, teacher, False, arms=shared, part=0)
        extra, more = students.relabel(
            s, teacher, False, arms={"wide": arms["wide"]}, part=1
        )
        train = np.concatenate([train, extra])
        labels["wide"] = np.concatenate([labels["base"], more["wide"]])
    else:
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
        # One physical shape for all fits. Sampling is restricted to valid rows.
        count = len(labels[arm])
        other = np.zeros_like(train[:, 16:])
        other[:count, :10] = train[:count, 16:26]
        other[:count, 10:14] = labels[arm]
        other = jax.device_put(other)
        costs = s.settings["label_seconds_per_panel"]
        per_panel = (costs["base"] + costs["wide"]) / 2 if arm == "wide" else costs[arm]
        state, elapsed, previous = initial, 0.0, 0
        for step in STEPS:
            state, sec = students.fit(
                s,
                state,
                boards,
                other,
                jax.random.key(a.seed + 1),
                0,
                count,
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
                positions_labeled=count,
                label_seconds=per_panel,
                estimated_seconds=elapsed + count * per_panel / students.PANEL,
                vs_start=efficiency_trial.paired(games, start),
                vs_learned=efficiency_trial.paired(games, learned[step])
                if step in learned
                else None,
            )
    last = STEPS[-1]
    row = s.rows[f"adaptive-{last}"]
    if breadth:
        wide = s.rows[f"wide-{last}"]
        fixed = s.rows[f"fixed-{last}"]
        s.finish(
            prep.difference(wide, fixed),
            f"Twice the data at 256 versus fixed 512 changed mean score by {replay.pair_text(wide['vs_control'])}. "
            f"Learned versus fixed 512 changed it by {replay.pair_text(row['vs_control'])}.",
            "Same frozen teacher, new sampling seed and evaluation deals. Time estimates include warmed label generation and fitting only. The wider arm shares the first half of its positions with all other arms.",
            total,
            "updates",
        )
        return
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
    if a.study == "routing-confirm":
        return confirm(s)
    initial, teacher, arms = inputs(s)
    if a.study == "routing-play":
        s.settings.update(explore=False, lanes=a.games)
        play(s, teacher, arms)
    else:
        distill(s, initial, teacher, arms)
