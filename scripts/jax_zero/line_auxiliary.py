"""Remove survival alone and all auxiliary labels from the quarter model."""

import time

import jax
import numpy as np

from . import architecture_trial as trial
from . import attention, efficiency_trial, scale_trial
from . import line_outcomes as outcomes
from . import line_prepare as prep
from . import line_replay_trial as replay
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
    (boards, other), edges, valid = replay.load(
        a.root, a.game_seed, a.games, s.progress
    )
    if {str(k): v for k, v in edges.items()} != bounds:
        raise ValueError("replay split changed")
    initial = scale_trial.initial(trial.init("lines", a.seed))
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

    models = {"all": (prep.checkpoint(a, "wideq"), control_time)}
    for i, arm in enumerate(("tiles", "none")):
        label, count = ARMS[arm]
        s.progress(
            "Compiling training step", i * STEPS, 2 * STEPS, "updates", method=label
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
                2 * STEPS,
                "updates",
                method=label,
                step=step,
                rate=step / elapsed,
                loss=float(stats[:, 0].mean()),
            )
        trial.save(a.output / f"{arm}-{STEPS}.npz", state[3])
        trial.save(a.output / f"{arm}-state-{STEPS}.npz", state)
        models[arm] = (attention.mixed(state[3]), elapsed)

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
