"""Swipe-line self-play using a pinned choice from the offline routing screen."""

from . import attention, search, training_search, v1

UTILITY = [1, 2, 4, 8]


def settings(tree, passes=3):
    return {
        "passes": passes,
        "milestones": UTILITY,
        "exploration": search.PUCT,
        "batch": v1.BATCH,
        "search": v1.self_play_settings("baseline", tree),
    }


def prepare(root, *, report=None, variant=None, passes=3):
    """Pin once at initialization. Resume from the run directory alone."""
    path = root / "actor.json"
    if report is None and variant is None:
        config = v1.read(path)
        params = config["search"]
        tree = (
            training_search.Plan.from_settings(params, v1.BATCH, v1.SIMULATIONS)
            if params.get("tree") == "staged"
            else "baseline"
        )
        if settings(tree, passes) != config:
            raise ValueError("incompatible self-play settings")
        return tree
    if variant in ("policy768", "drift768") and report is None:
        tree = training_search.Plan(variant.removesuffix("768"), direct=3)
    elif variant == "base" and report is None:
        tree = "baseline"
    else:
        if not report or not variant:
            raise ValueError("choose a completed routing report and variant")
        screen = v1.read(report)
        meta = screen["settings"]
        if (
            meta["study"] not in ("deep-routing", "routing-time")
            or meta["model"] != "wideq-96000"
            or meta["milestones"] != UTILITY
            or not meta["explore"]
            or meta["features"] != list(training_search.FEATURES)
            or meta["batch"] != v1.BATCH
            or variant not in meta["plans"]
            or "short_answer" not in screen
            or "relative_time" not in screen["results"].get(variant, {})
        ):
            raise ValueError("unfinished or incompatible routing experiment")
        tree = training_search.Plan.from_settings(
            meta["plans"][variant], v1.BATCH, v1.SIMULATIONS
        )
    config = settings(tree, passes)
    if path.exists():
        if v1.read(path) != config:
            raise ValueError("cannot change search during a run")
    else:
        v1.save(path, config)
    return tree


def model(weights, passes=3):
    if "lines" not in weights or len(weights["blocks"]) != passes:
        raise ValueError("wrong swipe-line architecture")
    return search.outcome_model(attention.mixed(weights), utility=UTILITY)


def collect(
    root,
    generation,
    stream,
    weights,
    out,
    *,
    passes=3,
    train_games=None,
    held_games=None,
):
    """Use the current network, never the frozen calibration checkpoint."""
    tree = prepare(root, passes=passes)
    if len(stream.stream.ids) != v1.BATCH:
        raise ValueError("wrong self-play batch")
    return v1.collect(
        root,
        generation,
        stream,
        model(weights, passes),
        out,
        tree=tree,
        train_games=train_games,
        held_games=held_games,
    )
