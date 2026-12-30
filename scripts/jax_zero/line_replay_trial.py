"""Measure data breadth and adaptation to recorded, chronological replay.

All labels come from past self-play. Nothing here can measure how the student's
own moves change its future training data. Use the original holdout split and
preserve the complete Adam and EMA state across simulated boundaries.
"""

import json
import time

import jax
import numpy as np

from . import architecture_trial as trial
from . import distill_trial as dt
from . import efficiency_trial, line_model, scale_trial, v1_metrics, v1_stream
from . import v1_eval as ev

FIRST, BASE, LAST = 25, 44, 48
PER_GENERATION = 48000
DEPTH = {"base": 3, "shallow": 2, "deep": 6}
ARM_NAMES = {
    **{arm: f"{n} passes" for arm, n in DEPTH.items()},
    "short": "3 gen · 1×",
    "smallq": "3 gen · ¼",
    "wide": "20 gen · 1×",
    "wideq": "20 gen · ¼",
    "half": "20 gen · ½",
    "eighth": "20 gen · ⅛",
    "sixteenth": "20 gen · 1/16",
    "frozen": "Fixed replay",
    "rolling": "New replay",
    "faster": "New replay · 4× LR",
    "fixed4": "Fixed replay · 4× LR",
    "rolling8": "New replay · 8× LR",
}
RATE_SCALES = {"faster": 4, "fixed4": 4, "rolling8": 8}
SOURCES = {"rotation": "window", "rates": "weights"}
MULTIPLIERS = {"wideq": 0.25, "half": 0.5, "eighth": 0.125, "sixteenth": 0.0625}
STUDIES = {
    "capacity": (tuple(DEPTH), (24000, 48000, 96000)),
    "weights": (tuple(MULTIPLIERS), (24000, 48000, 96000)),
    "window": (("short", "smallq", "wide", "wideq"), (24000, 48000, 96000)),
    "rotation": (("frozen", "rolling", "faster"), (48000, 96000, 144000, 192000)),
    "rates": (
        ("rolling", "faster", "fixed4", "rolling8"),
        (48000, 96000, 144000, 192000),
    ),
}


def window(arm, step):
    """Inclusive generation range for a one-based additional optimizer step."""
    if arm in MULTIPLIERS or arm in DEPTH:
        arm = "wide"
    if arm == "smallq":
        arm = "short"
    if step < 1 or step > (96000 if arm in ("short", "wide") else 4 * PER_GENERATION):
        raise ValueError(step)
    if arm not in ARM_NAMES:
        raise ValueError(arm)
    end = (
        BASE
        if arm in ("short", "wide", "frozen", "fixed4")
        else BASE + 1 + (step - 1) // PER_GENERATION
    )
    return (end - (2 if arm == "short" else 19), end)


def score_weight(arm):
    if arm in MULTIPLIERS:
        return MULTIPLIERS[arm]
    return 1.0 if arm in ("short", "wide") else 0.25


def load(root, game_seed, games, progress):
    seen = set()
    meta = {}
    edges = {FIRST: 0}
    for g in range(FIRST, LAST + 1):
        folder = root / f"gen-{g:04d}"
        dt.verified(folder, ["episodes.npy"])
        ep = np.load(folder / "episodes.npy", allow_pickle=False)
        ids = set(ep[:, 0].tolist())
        if (
            len(ids) != len(ep)
            or seen.intersection(ids)
            or ids.intersection(range(game_seed, game_seed + games))
        ):
            raise ValueError(f"duplicate game ids at {g}")
        seen.update(ids)
        if (
            (ep[:, 6] == 0).sum() != 2048
            or (ep[:, 6] == 1).sum() != 21
            or len(ep) != 2069
        ):
            raise ValueError(f"incomplete generation {g}")
        meta[g] = ep
        edges[g + 1] = edges[g] + int(ep[ep[:, 6] == 0, 1].sum())
    n = edges[LAST + 1]
    boards = np.empty((n, 16), dtype=np.uint8)
    other = np.empty((n, 18), dtype=np.float32)
    held = []
    for g, ep in meta.items():
        progress(f"Packing Gen {g} of {LAST}")
        folder = root / f"gen-{g:04d}"
        dt.verified(folder, ["replay.zst"])
        with v1_stream.compressed(folder / "replay.zst", False) as stream:
            for group in (0, 1):
                rows = v1_stream.get(stream)
                lengths = ep[ep[:, 6] == group, 1]
                if rows.shape != (int(lengths.sum()), 34) or not np.array_equal(
                    np.flatnonzero(rows[:, 31] == 1) + 1, lengths.cumsum()
                ):
                    raise ValueError(f"episode boundaries at {g}")
                if group == 0:
                    sl = slice(edges[g], edges[g + 1])
                    boards[sl] = rows[:, :16]
                    other[sl] = rows[:, 16:]
                elif g > BASE:
                    held.append(rows)
    # Future holdout games never enter the sample pool, even when rolling.
    valid = v1_metrics.sample(np.concatenate(held), 65536, 828)
    return jax.device_put((boards, other)), edges, valid


def pair_text(delta):
    mean, lo, hi = delta
    return f"{mean:+,.0f} points (95% interval {lo:+,.0f} to {hi:+,.0f})"


def findings(study, rows, step):
    if study == "capacity":
        summary = ", ".join(
            f"{depth} passes {rows[f'{arm}-{step}']['mean_score']:,.0f}"
            for arm, depth in DEPTH.items()
        )
        timed = [r for r in rows.values() if "vs_time" in r]
        similar = ", ".join(
            f"{r['label']} {pair_text(r['vs_time'])} at {r['step']:,} updates"
            for r in timed
        )
        return (
            f"At {step:,} updates the mean scores were {summary}.",
            f"Compared with three passes at 48k using similar training time, {similar}. One seed. Timings exclude compilation and evaluation.",
        )
    if study == "weights":
        base = rows[f"wideq-{step}"]
        challenger = max(
            (rows[f"{name}-{step}"] for name in MULTIPLIERS if name != "wideq"),
            key=lambda row: row["mean_score"],
        )
        return (
            (
                f"At {step:,} updates the highest alternative to quarter weight was {challenger['score_weight']:g}× "
                f"at {challenger['mean_score']:,.0f} versus {base['mean_score']:,.0f} for quarter. "
                f"Difference {pair_text(challenger['vs_control'])}."
            ),
            "Exploratory screen of three alternatives on the same deals. Test again with search and a fresh panel before choosing the training weight.",
        )
    if study == "window":
        result = rows[f"wideq-{step}"]
        delta = result["vs_full_weight"]
        return (
            (
                f"With 20 generations, quarter score weight averaged {result['mean_score']:,.0f} "
                f"versus {rows[f'wide-{step}']['mean_score']:,.0f} at full weight. Difference {pair_text(delta)}."
            ),
            f"At quarter weight, expanding replay from 3 to 20 generations changed mean by {pair_text(result['vs_short'])}. The larger window also contains older policies.",
        )
    rolling = rows[f"rolling-{step}"]
    faster = rows[f"faster-{step}"]
    if study == "rates":
        higher = rows[f"rolling8-{step}"]
        fixed = rows[f"fixed4-{step}"]
        return (
            (
                f"On a second training seed, raising the learning rate from 1× to 4× on changing replay changed the mean by {pair_text(faster['vs_rolling'])}. "
                f"Going from 4× to 8× changed it by {pair_text(higher['vs_faster'])}."
            ),
            (
                f"At 4×, keeping the original replay instead of rotating it changed the mean by {pair_text(fixed['vs_faster'])}. "
                "The control uses 1× with changing replay. The intervals measure deal variation on fixed models. Replay comes from the Transformer."
            ),
        )
    return (
        (
            f"After four replay updates, rotating the window changed the mean by {pair_text(rolling['vs_control'])} versus fixed data. "
            f"On rotating data, 4× learning rate changed it by {pair_text(faster['vs_rolling'])}."
        ),
        "All arms restored the same 96k Adam and EMA checkpoint. The control keeps training on the initial 20 generations. The intervals cover paired deals for one fit. The student did not generate these games.",
    )


def start_state(study, seed, output):
    fresh = scale_trial.initial(trial.init("lines", seed))
    if study in ("window", "weights", "capacity"):
        return fresh
    source = output.parent / SOURCES[study]
    settings = json.loads((source / "screen.json").read_text())["settings"]
    if (
        settings["study"] != SOURCES[study]
        or settings["seed"] != seed
        or json.loads((source / "live.json").read_text())["phase"] != "Completed"
    ):
        raise ValueError("incompatible replay checkpoint")
    state = trial.restore(source / "wideq-state-96000.npz", fresh)
    if int(state[-1]) != 96000:
        raise ValueError("wrong optimizer age")
    return state


def run(a):
    arms, steps = STUDIES[a.study]
    a.output.mkdir(parents=True)
    started = time.time()
    total = len(arms) * max(steps)

    def progress(phase, done=0, **extra):
        ev.save(
            a.output / "live.json",
            {
                "started": started,
                "time": time.time(),
                "phase": phase,
                "done": done,
                "total": total,
                **extra,
            },
        )

    # A transfer is staged outside data/ until checksums have been verified.
    for _ in range(60):
        if (a.root / f"gen-{LAST:04d}" / "replay.zst").is_file():
            break
        progress("Waiting for verified replay")
        time.sleep(10)
    progress("Verifying replay")
    initial = start_state(a.study, a.seed, a.output)
    (boards, other), edges, valid = load(a.root, a.game_seed, a.games, progress)
    info = {
        "settings": {
            "study": a.study,
            "seed": a.seed,
            "game_seed": a.game_seed,
            "games": a.games,
            "steps": steps,
            "arms": arms,
            "batch": scale_trial.BATCH,
            "held": len(valid),
            "age": int(initial[-1]),
            "boundaries": edges,
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
        },
        "results": {},
    }
    print(info["settings"], flush=True)
    online = a.study in SOURCES
    key = jax.random.key(a.seed + 1)

    def block(state, arm, step):
        first, last = window(arm, step)
        start = edges[first]
        count = edges[last + 1] - start
        if not 0 <= start < start + count <= len(boards):
            raise ValueError("invalid window")
        return jax.block_until_ready(
            scale_trial.block(
                state,
                boards,
                other,
                key,
                bf16=True,
                online=online,
                valid_rows=np.int32(count),
                row_start=np.int32(start),
                lr_scale=np.float32(RATE_SCALES.get(arm, 1)),
                score_weight=np.float32(score_weight(arm)),
            )
        )

    progress("Compiling training step")
    block(initial, arms[0], 1)
    refs = {}
    budget = None
    if online:
        progress("Evaluating shared starting policy")
        base, row = dt.measure(initial[3], valid, a.game_seed, a.games)
        row["label"] = "Starting policy"
        info["results"]["start-0"] = row
        np.save(a.output / "start-0.npy", base)
        ev.save(a.output / "screen.json", info)
    for i, arm in enumerate(arms):
        state = initial
        if a.study == "capacity" and i:
            progress("Compiling training step", i * max(steps), method=ARM_NAMES[arm])
            state = scale_trial.initial(line_model.initialize(a.seed, depth=DEPTH[arm]))
            block(state, arm, 1)
        matched = False
        sec = 0.0
        for step in range(1000, max(steps) + 1, 1000):
            start = time.monotonic()
            state, stats = block(state, arm, step)
            sec += time.monotonic() - start
            stats = np.asarray(stats)
            if not np.isfinite(stats).all() or int(state[-1]) != step + int(
                initial[-1]
            ):
                raise FloatingPointError(arm)
            first, last = window(arm, step)
            at_time = budget is not None and i > 0 and not matched and sec >= budget
            evaluate = step in steps or at_time
            progress(
                ("Evaluating" if evaluate else "Training") + f" · Gen {first}–{last}",
                i * max(steps) + step,
                method=ARM_NAMES[arm],
                step=step,
                rate=step / sec,
                loss=float(stats[:, 0].mean()),
            )
            if not evaluate:
                continue
            games, row = dt.measure(state[3], valid, a.game_seed, a.games)
            if a.study == "capacity":
                row.update(
                    params=sum(x.size for x in jax.tree.leaves(state[3])),
                    depth=DEPTH[arm],
                )
                if not i and step == 48000:
                    budget = sec
                if at_time:
                    matched = True
                    row.update(
                        time_control_seconds=budget,
                        vs_time=efficiency_trial.paired(games, refs[48000]),
                    )
            refs[arm, step] = games
            if a.study == "window" and arm in ("smallq", "wideq"):
                full = "short" if arm == "smallq" else "wide"
                row["vs_full_weight"] = efficiency_trial.paired(games, refs[full, step])
            if a.study == "window" and arm in ("wide", "wideq"):
                small = "short" if arm == "wide" else "smallq"
                row["vs_short"] = efficiency_trial.paired(games, refs[small, step])
            if not i:
                refs[step] = games
            if arm == "faster":
                row["vs_rolling"] = efficiency_trial.paired(
                    games, refs["rolling", step]
                )
            if arm in ("rolling8", "fixed4"):
                row["vs_faster"] = efficiency_trial.paired(games, refs["faster", step])
            if online:
                row["vs_start"] = efficiency_trial.paired(games, base)
            if step in refs:
                row["vs_control"] = efficiency_trial.paired(games, refs[step])
            row.update(
                label=ARM_NAMES[arm],
                score_weight=score_weight(arm),
                train_seconds=sec,
                first=first,
                last=last,
                step=step,
                positions=edges[last + 1] - edges[first],
                lr=float(stats[-1, 2]),
            )
            tag = f"{arm}-{step}"
            info["results"][tag] = row
            np.save(a.output / f"{tag}.npy", games)
            trial.save(a.output / f"{tag}.npz", state[3])
            if step == max(steps):
                trial.save(a.output / f"{arm}-state-{step}.npz", state)
            ev.save(a.output / "screen.json", info)
            print(
                tag,
                round(row["mean_score"]),
                row.get("vs_control", row.get("vs_time")),
                round(sec, 1),
                flush=True,
            )
    info["conclusion"], info["note"] = findings(a.study, info["results"], max(steps))
    ev.save(a.output / "screen.json", info)
    progress("Completed", total)
