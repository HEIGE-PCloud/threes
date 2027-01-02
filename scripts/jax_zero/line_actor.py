"""Swipe-line self-play using a pinned choice from the offline routing screen."""

from . import attention, game, network, rollout, search, training_search, v1

UTILITY = [1, 2, 4, 8]


def settings(tree, passes=3, *, scalar=False, gain=False):
    target = (
        {"value": "final_score", "scale": game.SCORE_SCALE}
        if scalar
        else {"milestones": UTILITY}
    )
    if tree == "root-scaled" and not gain:
        raise ValueError("root scaling requires discounted gain")
    if gain:
        if not scalar or tree not in ("baseline", "root-scaled"):
            raise ValueError("discounted gain requires scalar PUCT search")
        target = {
            "value": "discounted_gain",
            "discount": game.GAIN_DISCOUNT,
            "scale": "board_score_plus_floor",
            "floor": game.GAIN_FLOOR,
        }
    return {
        "passes": passes,
        **target,
        "exploration": search.PUCT,
        "batch": v1.BATCH,
        "search": v1.self_play_settings("baseline", tree),
    }


def prepare(root, *, report=None, variant=None, passes=3, scalar=False, gain=False):
    """Pin once at initialization. Resume from the run directory alone."""
    path = root / "actor.json"
    if report is None and variant is None:
        config = v1.read(path)
        params = config["search"]
        tree = (
            training_search.Plan.from_settings(params, v1.BATCH, v1.SIMULATIONS)
            if params.get("tree") == "staged"
            else params.get("tree", "baseline")
        )
        if isinstance(tree, str) and tree not in ("baseline", "root-scaled"):
            raise ValueError("unknown pinned search")
        if settings(tree, passes, scalar=scalar, gain=gain) != config:
            raise ValueError("incompatible self-play settings")
        return tree
    if variant in ("policy768", "drift768") and report is None:
        tree = training_search.Plan(variant.removesuffix("768"), direct=3)
    elif variant in ("base", "root-scaled") and report is None:
        tree = "baseline" if variant == "base" else variant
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
    config = settings(tree, passes, scalar=scalar, gain=gain)
    if path.exists():
        if v1.read(path) != config:
            raise ValueError("cannot change search during a run")
    else:
        v1.save(path, config)
    return tree


def model(weights, passes=3):
    if "lines" not in weights or len(weights["blocks"]) != passes:
        raise ValueError("wrong swipe-line architecture")
    if network.scalar_score(weights):
        return attention.mixed(weights)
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
    endgame=False,
    tiered_discount=False,
):
    """Use the current network, never the frozen calibration checkpoint."""
    scalar = network.scalar_score(weights)
    tree = prepare(
        root, passes=passes, scalar=scalar, gain=network.discounted_gain(weights)
    )
    if scalar and (
        stream.history.gamma != network.discount(weights)
        or tree not in ("baseline", "root-scaled")
    ):
        raise ValueError("scalar search and replay discount must match the model")
    if len(stream.stream.ids) != v1.BATCH:
        raise ValueError("wrong self-play batch")
    if tiered_discount and not endgame:
        raise ValueError("scheduled discount requires the endgame actor")
    if endgame:
        if tree != "root-scaled":
            raise ValueError("endgame extension requires the V9 actor")
        tree = rollout.DISCOUNT_TREE if tiered_discount else rollout.ENDGAME_TREE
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
