"""Remove survival alone and all auxiliary labels from the quarter model."""

import json
import time

import jax
import numpy as np

from . import architecture_trial as trial
from . import attention, efficiency_trial, line_model, scale_trial
from . import line_outcomes as outcomes
from . import line_prepare as prep
from . import line_replay_trial as replay
from . import line_search_trial as comparison
from . import v1_eval as ev

ARMS = {
    "all": ("All eight", 8),
    "tiles": ("No survival", 7),
    "none": ("No auxiliaries", 0),
}
STEPS = 96000


def reference(a):
    fit = outcomes.source(a, "weights")
    row = fit["results"][f"wideq-{STEPS}"]
    if (row["first"], row["last"], row["score_weight"], fit["settings"]["age"]) != (
        25,
        44,
        0.25,
        0,
    ):
        raise ValueError("unexpected quarter training setup")
    report = outcomes.source(a, "outcome-full", reuse_panel=True)
    meta = report["settings"]
    if meta["simulations"] != 256 or meta["score_discount"] != 0.995 or meta["explore"]:
        raise ValueError("unexpected control search")
    games = np.load(a.output.parent / "outcome-full" / "score.npy", allow_pickle=False)
    np.testing.assert_array_equal(
        games[:, 0], np.arange(a.game_seed, a.game_seed + a.games)
    )
    if any(report["results"]["score"][k] != v for k, v in ev.summary(games).items()):
        raise ValueError("reference games mismatch")
    return fit["settings"]["boundaries"], row["train_seconds"], games


def train(s, bounds, arms):
    """Fit each (label, auxiliary count, depth) arm on identical draws."""
    a = s.a
    (boards, other), edges, valid = replay.load(
        a.root, a.game_seed, a.games, s.progress
    )
    if {str(k): v for k, v in edges.items()} != bounds:
        raise ValueError("replay split changed")
    key = jax.random.key(a.seed + 1)

    def block(state, aux_count):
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
                score_weight=np.float32(0.25),
                aux_count=aux_count,
            )
        )

    models = {}
    for i, (arm, (label, count, depth)) in enumerate(arms.items()):
        initial = scale_trial.initial(line_model.initialize(a.seed, depth=depth))
        s.progress(
            "Compiling training step",
            i * STEPS,
            len(arms) * STEPS,
            "updates",
            method=label,
        )
        block(initial, count)
        state = initial
        elapsed = 0.0
        for step in range(scale_trial.INTERVAL, STEPS + 1, scale_trial.INTERVAL):
            start = time.monotonic()
            state, stats = block(state, count)
            elapsed += time.monotonic() - start
            stats = np.asarray(stats)
            if not np.isfinite(stats).all() or int(state[-1]) != step:
                raise FloatingPointError(arm)
            s.progress(
                "Training · Gen 25–44",
                i * STEPS + step,
                len(arms) * STEPS,
                "updates",
                method=label,
                step=step,
                rate=step / elapsed,
                loss=float(stats[:, 0].mean()),
            )
        trial.save(a.output / f"{arm}-{STEPS}.npz", state[3])
        trial.save(a.output / f"{arm}-state-{STEPS}.npz", state)
        models[arm] = (attention.mixed(state[3]), elapsed)
    return models, valid


def run(a):
    bounds, control_time, control = reference(a)
    s = prep.Study(a)
    s.settings.update(
        arms=ARMS,
        score_weight=0.25,
        aux_weight_per_target=0.25 / 8,
        batch=scale_trial.BATCH,
        steps=STEPS,
        simulations=[0, 256],
        control_experiment="24",
        explore=False,
    )
    models, valid = train(s, bounds, {k: (*ARMS[k], 3) for k in ("tiles", "none")})
    models["all"] = (prep.checkpoint(a, "wideq"), control_time)

    total = 5 * a.games
    offset = 0
    for sims in (0, 256):
        for arm, (label, _) in ARMS.items():
            model, seconds = models[arm]
            if sims and arm == "all":
                games = control
            else:
                games = s.play(model, sims, label, offset, total)
                offset += a.games
            if arm == "all":
                ref = games
            if arm == "tiles":
                tiles = games
            extra = {}
            if arm == "none":
                extra["vs_tiles"] = efficiency_trial.paired(games, tiles)
            if not sims:
                extra["policy_loss"] = float(outcomes.held_out(model, valid)[1])
            s.record(
                f"{arm}-{sims}",
                label,
                games,
                ref,
                simulations=sims,
                train_seconds=seconds,
                **extra,
            )
    primary = s.rows["tiles-256"]
    secondary = s.rows["none-256"]
    s.finish(
        prep.difference(primary, s.rows["all-256"]),
        f"At 256 simulations, dropping survival alone changed the mean by {replay.pair_text(primary['vs_control'])}.",
        f"Dropping all eight labels changed it by {replay.pair_text(secondary['vs_control'])}. "
        f"Removing the seven tile labels after dropping survival changed it by {replay.pair_text(secondary['vs_tiles'])}. "
        "Single training seed. Reuses the quarter control from experiment 24.",
        total,
    )


def depth_controls(a):
    """Validate the archived 96k controls against the training and gameplay manifests."""
    fit = outcomes.source(a, "capacity")
    folder = a.output.parent / "depth-search"
    report = json.loads((folder / "screen.json").read_text())
    meta = report["settings"]
    if (
        json.loads((folder / "live.json").read_text())["phase"] != "Completed"
        or meta["study"] != "depth-search"
        or meta["discount"] != 0.995
        or meta["explore"]
        or meta["simulations"] != [0, 256]
        or meta["games"] != a.games
        or meta["game_seed"] != a.game_seed
        or fit["settings"]["age"] != 0
    ):
        raise ValueError("incompatible depth controls")
    original = json.loads((a.output.parent / "auxiliary" / "screen.json").read_text())[
        "settings"
    ]
    if original["seed"] == a.seed:
        raise ValueError("repeated training seed")
    comparison.independent(original, a)
    controls = {}
    for name, depth in (("base", 3), ("deep", 6)):
        row = fit["results"][f"{name}-{STEPS}"]
        if (
            row["first"],
            row["last"],
            row["depth"],
            row["score_weight"],
            row["step"],
        ) != (25, 44, depth, 0.25, STEPS):
            raise ValueError("mismatched training setup")
        for sims in (0, 256):
            tag = f"{name}0-{sims}"
            label = report["results"][tag]
            games = np.load(folder / f"{tag}.npy", allow_pickle=False)
            np.testing.assert_array_equal(
                games[:, 0], np.arange(a.game_seed, a.game_seed + a.games)
            )
            if (
                label["training_seed"] != a.seed
                or label["source"] != "capacity"
                or label["simulations"] != sims
                or any(label[k] != v for k, v in ev.summary(games).items())
            ):
                raise ValueError("mismatched control results")
            controls[depth, sims] = games, row["train_seconds"]
    return fit["settings"]["boundaries"], controls


def replicate(a):
    bounds, controls = depth_controls(a)
    s = prep.Study(a)
    arms = {f"none{d}": (f"{d} passes · no extras", 0, d) for d in (3, 6)}
    s.settings.update(
        arms=arms,
        steps=STEPS,
        score_weight=0.25,
        batch=scale_trial.BATCH,
        control_experiment="25",
        simulations=[0, 256],
        explore=False,
        score_discount=0.995,
    )
    models, _ = train(s, bounds, arms)
    total = 4 * a.games
    done = 0
    for depth in (3, 6):
        key = f"none{depth}"
        model, elapsed = models[key]
        name = arms[key][0]
        for sims in (0, 256):
            ref, seconds = controls[depth, sims]
            s.record(
                f"all{depth}-{sims}",
                f"{depth} passes · all eight",
                ref,
                ref,
                train_seconds=seconds,
                simulations=sims,
                depth=depth,
            )
            games = s.play(model, sims, name, done, total)
            done += a.games
            s.record(
                f"{key}-{sims}",
                name,
                games,
                ref,
                train_seconds=elapsed,
                simulations=sims,
                depth=depth,
            )
    primary = s.rows["none3-256"]
    other = s.rows["none6-256"]
    s.finish(
        prep.difference(primary, s.rows["all3-256"]),
        f"On the second training seed, removing all extra losses at three passes changed mean score by {replay.pair_text(primary['vs_control'])}.",
        f"At six passes the change was {replay.pair_text(other['vs_control'])}. Both comparisons use experiment 25’s archived controls and 256 simulations. Intervals capture deal variation within this seed.",
        total,
    )
