"""Compare update schedules and learnability of search visits on recorded boards."""

import time

import jax
import numpy as np

from . import architecture_trial as trial
from . import (
    attention,
    distill_trial,
    efficiency,
    efficiency_trial,
    network,
    scale_trial,
    search,
    v1_metrics,
)
from . import line_outcomes as outcomes
from . import line_prepare as prep
from . import line_replay_trial as replay
from . import v1_eval as ev

ROUNDS = 4
GRID = ((48000, 4), (48000, 8), (24000, 4), (24000, 8), (12000, 4), (12000, 8))
PANEL = 8192
TRAIN_PANELS = 128
HELD_PANELS = 4
STUDENT_STEPS = 4000


def sample_bounds(start, count, split=None):
    """One randint range per draw, with the same compiled shape in both arms."""
    size = scale_trial.BATCH
    if split is None:
        return np.full(size, start, np.int32), np.full(size, count, np.int32)
    if size % 2 or not start < split < start + count:
        raise ValueError("invalid replay split")
    low = np.repeat(np.array([start, split], np.int32), size // 2)
    width = np.repeat(
        np.array([split - start, start + count - split], np.int32), size // 2
    )
    return low, width


def fit(
    s,
    state,
    boards,
    other,
    key,
    start,
    count,
    updates,
    mult,
    mode,
    offset,
    total,
    label,
    *,
    strata=None,
):
    if not 0 <= start < start + count <= len(boards):
        raise ValueError("invalid replay bounds")
    age = int(state[-1])
    low, width = (np.int32(start), np.int32(count)) if strata is None else strata

    def block(state):
        return jax.block_until_ready(
            scale_trial.block(
                state,
                boards,
                other,
                key,
                bf16=True,
                online=True,
                valid_rows=width,
                row_start=low,
                lr_scale=np.float32(mult),
                outcome=mode,
            )
        )

    if offset == 0:
        s.progress("Compiling training step", 0, total, "updates")
        block(state)
    begin = time.monotonic()
    for i in range(scale_trial.INTERVAL, updates + 1, scale_trial.INTERVAL):
        state, stats = block(state)
        elapsed = time.monotonic() - begin
        stats = np.asarray(stats)
        if not np.isfinite(stats).all() or int(state[-1]) != age + i:
            raise FloatingPointError(label)
        s.progress(
            "Offline training",
            offset + i,
            total,
            "updates",
            method=label,
            step=i,
            rate=i / elapsed,
            loss=float(stats[:, 0].mean()),
        )
    return state, elapsed


def greedy(model, a):
    return ev.play(model, 0, a.games, lambda *_: None, seed=a.game_seed)


def grid(s):
    a = s.a
    (boards, other), edges, valid = replay.load(
        a.root, a.game_seed, a.games, s.progress
    )
    initial = prep.restore(a)
    recency = a.study == "recency"
    schedules = ((24000, 4), (24000, 4)) if recency else GRID
    total = sum(n * ROUNDS for n, _ in schedules)
    s.settings.update(
        rounds=ROUNDS,
        schedules=schedules,
        held=len(valid),
        batch=scale_trial.BATCH,
        start_age=int(initial[-1]),
        search_games=min(1024, a.games),
        simulations=32,
    )
    s.progress("Evaluating shared start", 0, total, "updates")
    base = greedy(attention.mixed(initial[3]), a)
    s.record("start", "Starting policy", base, base, round=0, simulations=0)
    controls = {}
    offset = 0
    if recency:
        s.settings.update(newest_generations=5, recent_fraction=0.5, window=20)
    for index, (updates, mult) in enumerate(schedules):
        tag = f"{updates // 1000}k-{mult}x"
        name = f"{updates // 1000}k · {mult}×"
        if recency:
            tag, name = (
                ("recent", "Half from newest five")
                if index
                else ("uniform", "Uniform replay")
            )
        state = initial
        seconds = 0.0
        for r in range(1, ROUNDS + 1):
            first, last = 25 + r, 44 + r
            start = edges[first]
            count = edges[last + 1] - start
            strata = None
            if recency:
                strata = sample_bounds(start, count, edges[last - 4] if index else None)
            state, sec = fit(
                s,
                state,
                boards,
                other,
                jax.random.key(a.seed + 1),
                start,
                count,
                updates,
                mult,
                "multi",
                offset,
                total,
                f"{name} · round {r}",
                strata=strata,
            )
            seconds += sec
            offset += updates
            s.progress("Evaluating policy", offset, total, "updates", method=name)
            model = attention.mixed(state[3])
            brier, policy = np.asarray(outcomes.held_out(model, valid))
            games = greedy(model, a)
            if not index:
                controls[r] = games
            delta = efficiency_trial.paired(games, base)
            s.record(
                f"{tag}-{r}",
                name,
                games,
                controls[r],
                round=r,
                simulations=0,
                first=first,
                last=last,
                updates=updates,
                lr=mult * 1.6e-5,
                train_seconds=seconds,
                policy_loss=float(policy),
                win_brier=float(brier),
                vs_start=delta,
                gain_per_minute=60 * delta[0] / seconds,
            )
        trial.save(a.output / f"{tag}.npz", state[3])
        trial.save(a.output / f"{tag}-state.npz", state)

        def report(_, turn, done, n, name=name, offset=offset):
            s.progress(
                f"32 simulations · {done:,}/{n:,} games · move {turn:,}",
                offset,
                total,
                "updates",
                method=name,
            )

        searched = ev.play(
            search.outcome_model(model, milestones=True),
            32,
            s.settings["search_games"],
            report,
            seed=a.game_seed,
        )
        if not index:
            control = searched
        s.record(
            f"{tag}-search",
            name,
            searched,
            control,
            round=ROUNDS,
            simulations=32,
            train_seconds=seconds,
            vs_greedy=efficiency_trial.paired(searched, games[: len(searched)]),
        )
    if recency:
        ref = s.rows["uniform-4"]
        challenger = s.rows["recent-4"]
        s.finish(
            prep.difference(challenger, ref),
            f"After four rounds, allocating half of each batch to the newest five groups changed greedy mean score by {replay.pair_text(challenger['vs_control'])}.",
            f"At 32 simulations, the difference was {replay.pair_text(s.rows['recent-search']['vs_control'])}. One seed, recorded Transformer games. Completion order can also change the mix of game lengths.",
            total,
            "updates",
        )
        return
    ref = s.rows["48k-4x-search"]
    winner = max(
        (r for r in s.rows.values() if r["simulations"] and r is not ref),
        key=lambda r: r["mean_score"],
    )
    s.finish(
        f"{winner['label']} led alternatives. " + prep.difference(winner, ref),
        f"At 32 simulations the strongest alternative to 48k at 4× was {winner['label']}. Difference {replay.pair_text(winner['vs_control'])}.",
        "Exploratory ranking. Each round uses a 20-generation window of recorded Transformer games. Training time excludes compilation, validation and self-play. Gain per minute compares greedy play to the common start.",
        total,
        "updates",
    )


def positions(a, held, panels, first=45, *, part=None):
    """Equal stratified samples of disjoint training or holdout games."""
    if panels % 4 or part not in (None, 0, 1) or (held and part is not None):
        raise ValueError("need four strata")
    rng = np.random.default_rng(a.seed + int(held))
    snapshots = []
    for gen in range(first, first + 4):
        path = a.root / f"gen-{gen:04d}"
        if not held or first != 45:
            distill_trial.verified(path, ["replay.zst", "episodes.npy"])
        rows, turns = efficiency.replay(path, held=held)
        size = panels * PANEL // 4
        # Both parts request exactly the same random permutation prefix, then
        # take opposite halves within each generation. No position repeats.
        idx = rng.choice(len(rows), size if part is None else 2 * size, replace=False)
        if part is not None:
            idx = idx[part * size : (part + 1) * size]
        snapshots.append((rows[idx], turns[idx]))
    rows = np.concatenate([x[0] for x in snapshots])
    turns = np.concatenate([x[1] for x in snapshots])
    order = rng.permutation(len(rows))
    return rows[order], turns[order]


def kernels(held, *, arms=None, reference=256):
    """Run actual trees. BF16 reductions can change after lane compaction."""
    budgets = (
        {"held": ("held", reference, "baseline")} if held else (arms or prep.BUDGETS)
    )
    return {
        k: jax.jit(efficiency.policy(tree, sims, not held))
        for k, (_, sims, tree) in budgets.items()
    }


def relabel(s, teacher, held, *, arms=None, reference=256, first=45, part=None):
    count = HELD_PANELS if held else TRAIN_PANELS
    rows, turns = positions(s.a, held, count, first, part=part)
    methods = kernels(held, arms=arms, reference=reference)
    result = {}
    costs = {k: [] for k in methods}
    for block in range(count):
        start = block * PANEL
        sl = slice(start, start + PANEL)
        states = efficiency.decode(rows[sl], turns[sl])
        offset_key = (
            TRAIN_PANELS + HELD_PANELS if part == 1 else int(held) * TRAIN_PANELS
        )
        keys = jax.random.split(
            jax.random.key(s.a.seed + 10000 + block + offset_key), PANEL
        )
        order = list(methods)
        if arms:
            # Time warmed end-to-end labeling, including fetching the policy.
            # Rotate the first arm to avoid always favoring the same one.
            offset = block % len(order)
            order = order[offset:] + order[:offset]
            jax.block_until_ready((states, keys))
        for k in order:
            begin = time.perf_counter()
            out, _ = methods[k](teacher, states, keys)
            p = np.asarray(out.policy)
            if arms and block:
                costs[k].append(time.perf_counter() - begin)
            if (
                not np.isfinite(p).all()
                or not np.allclose(p.sum(1), 1.0)
                or np.any(p[rows[sl, 22:26] < 0])
            ):
                raise ValueError("invalid policy labels")
            if k not in result:
                result[k] = np.empty((len(rows), 4), "f")
            result[k][sl] = p
        batches = 2 if s.a.study == "routing-breadth" else 1
        prior = batches if held else int(part == 1)
        s.progress(
            "Labeling held-out boards" if held else "Labeling training boards",
            (block + 1 + prior * TRAIN_PANELS) * PANEL,
            (batches * TRAIN_PANELS + HELD_PANELS) * PANEL,
            "boards",
        )
    if arms and count > 1:
        s.settings.setdefault("label_seconds_per_panel", {}).update(
            {k: float(np.median(times)) for k, times in costs.items()}
        )
    return rows, result


@jax.jit
def priors(net, rows):
    def predict(x):
        logits, _ = network.forward(net, x)
        return jax.nn.softmax(logits)

    return jax.lax.map(predict, rows.reshape(-1, 1024, 26)).reshape(-1, 4)


def distill(s):
    a = s.a
    initial = prep.restore(a)
    model = attention.mixed(initial[3])
    teacher = search.outcome_model(model, milestones=True)
    s.settings.update(
        train_positions=TRAIN_PANELS * PANEL,
        held=HELD_PANELS * PANEL,
        updates=STUDENT_STEPS,
        batch=scale_trial.BATCH,
        lr=6.4e-5,
        train_exploration=True,
        held_exploration=False,
    )
    train, labels = relabel(s, teacher, False)
    held, clean = relabel(s, teacher, True)
    start = greedy(model, a)

    def metrics(net):
        return v1_metrics.compare(np.asarray(priors(net, held[:, :26])), clean["held"])

    s.record("start", "Starting policy", start, start, imitation=metrics(model))
    total = len(prep.BUDGETS) * STUDENT_STEPS
    boards = jax.device_put(train[:, :16].astype("uint8"))
    for i, (arm, (name, _, _)) in enumerate(prep.BUDGETS.items()):
        other = train[:, 16:].copy()
        other[:, 10:14] = labels[arm]
        # Recorded return labels belong to the old Transformer, not this teacher.
        other[:, 14:] = 0
        state, sec = fit(
            s,
            initial,
            boards,
            jax.device_put(other),
            jax.random.key(a.seed + 1),
            0,
            len(train),
            STUDENT_STEPS,
            4,
            "policy",
            i * STUDENT_STEPS,
            total,
            name,
        )
        trial.save(a.output / f"{arm}.npz", state[3])
        net = attention.mixed(state[3])
        games = greedy(net, a)
        if not i:
            ref = games
        s.record(
            arm,
            name,
            games,
            ref,
            train_seconds=sec,
            imitation=metrics(net),
            vs_start=efficiency_trial.paired(games, start),
            target_tv=float(np.abs(labels[arm] - labels["full"]).sum(1).mean() / 2),
        )
    adaptive = s.rows["adaptive"]
    s.finish(
        prep.difference(adaptive, s.rows["full"]),
        f"Students trained on adaptive versus full visits differed by {replay.pair_text(adaptive['vs_control'])} without search.",
        "Identical starting weights, optimizer, batches and boards. Each student learns only visit probabilities. Held-out targets use 256 simulations without root noise. This isolates one round of learning from a frozen teacher.",
        total,
        "updates",
    )
