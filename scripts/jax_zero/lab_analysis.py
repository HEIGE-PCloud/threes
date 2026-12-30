"""Conservative summaries of paired gameplay results on the lab dashboard."""

NAMES = {
    "standard": "Transformer",
    "lines": "Swipe lines",
    "gated": "SwiGLU",
    "rms": "RMSNorm",
    "both": "SwiGLU + RMSNorm",
    "correct": "Prior correction",
    "quarter": "Quarter score weight",
    "square": "Squared visits",
    "mild": "Visits to the power 1.5",
}


def compare(rows, control, step):
    candidates = []
    for key, row in rows.items():
        name, _, count = key.partition("-")
        if count == str(step) and name != control:
            delta = row.get("vs_control", row.get("vs_visits"))
            if delta is not None:
                candidates.append((row["mean_score"], name, delta))
    if not candidates:
        return ""
    score, name, (mean, lo, hi) = max(candidates)
    base = rows[f"{control}-{step}"]["mean_score"]
    if lo > 0:
        status = "A positive result on this panel."
    elif hi < 0:
        status = "The control scored higher on this panel."
    else:
        status = "The difference is inconclusive."
    return (
        f"At {step:,} updates, {NAMES.get(name, name)} averaged {score:,.0f} "
        f"versus {base:,.0f} for the control. {status} "
        f"Paired difference {mean:+,.0f} points, 95% interval {lo:+,.0f} to {hi:+,.0f}."
    )


def summarize(kind, report):
    settings = report.get("settings", {})
    steps = settings.get("steps", [])
    if kind not in ("arch", "fit") or not steps:
        return {}
    rows = report["results"]
    control = "standard" if kind == "arch" else "visits"
    result = {"conclusion": compare(rows, control, max(steps))}
    if kind == "arch":
        matches = [
            (r["mean_score"], k.split("-")[0], r)
            for k, r in rows.items()
            if "vs_time" in r
        ]
        note = "The table compares models at equal updates. "
        if matches:
            score, name, row = max(matches)
            _, lo, hi = row["vs_time"]
            note += (
                f"Near the Transformer’s {row['time_control_seconds']:.1f} s training budget, "
                f"{NAMES[name]} led the challengers at {score:,.0f} in {row['train_seconds']:.1f} s "
                f"(paired 95% interval {lo:+,.0f} to {hi:+,.0f} points). "
            )
        result["note"] = note + (
            "Screening intervals cover game randomness only, without adjustment for "
            "selecting among several models. Check the second training seed before choosing."
        )
    elif len(steps) > 1:
        result["note"] = compare(rows, control, min(steps))
    return result


def overview(jobs):
    """One short finding per question, linked to the underlying comparisons."""
    complete = {j["id"]: j for j in jobs if j.get("state") == "complete" and "id" in j}
    findings = []
    covered = set()

    def add(title, text, *sources):
        ids = [k for k in sources if k in complete]
        if ids:
            covered.update(ids)
            findings.append({"title": title, "text": text, "ids": ids})

    for job in jobs:
        if job.get("kind") != "arch" or job.get("state") != "running":
            continue
        report = job.get("report", {})
        rows = report.get("results", {})
        common = [
            s
            for s in report.get("settings", {}).get("steps", [])
            if f"lines-{s}" in rows and f"standard-{s}" in rows
        ]
        if common:
            step = max(common)
            line = rows[f"lines-{step}"]
            base = rows[f"standard-{step}"]
            findings.append(
                {
                    "title": "Swipe lines · interim",
                    "text": (
                        f"From scratch at {step:,} updates, swipe lines averaged "
                        f"{line['mean_score']:,.0f} in {line['train_seconds']:.1f} s versus "
                        f"{base['mean_score']:,.0f} in {base['train_seconds']:.1f} s for the Transformer. "
                        f"One seed, {line['games']:,} paired deals. Timing excludes compilation and evaluation."
                    ),
                    "ids": [job["id"]],
                    "interim": True,
                }
            )
    for key in sorted(
        complete, key=lambda k: complete[k].get("modified", 0), reverse=True
    ):
        if key in ("10", "11") and {"10", "11"} <= complete.keys():
            if "10" not in covered:
                add(
                    "Quarter weight improves play with and without search",
                    "We gave the two score predictions a quarter of their usual training weight, keeping the move targets and rewards unchanged. With three generations of replay, mean score rose from 31,849 to 71,799 without search and from 50,416 to 116,466 at 32 simulations. Prior correction also helped at 32 simulations on a separate training seed.",
                    "10",
                    "11",
                )
            continue
        if key >= "10" and complete[key].get("conclusion"):
            add(complete[key]["title"], complete[key]["conclusion"], key)
    if "04" in complete:
        add(
            "Transformer moves without search",
            "Giving extra weight to moves that search preferred over the model raised mean score 5.8% on 16,384 fresh deals. Simply sharpening all targets was inconclusive. Held-out loss barely distinguished the strongest policy from the control.",
            "03",
            "04",
        )
    if "05" in complete:
        rows = complete["05"]["report"]["results"]
        checks = []
        for step in (12000, 48000):
            v = rows[f"visits-{step}"]["mean_score"]
            d, lo, hi = rows[f"correct-{step}"]["vs_visits"]
            status = " (inconclusive)" if lo <= 0 <= hi else ""
            checks.append(f"{d / v:+.1%} at {step // 1000}k updates{status}")
        cross = rows["correct-12000"].get("mean_score")
        lead = ""
        if cross and cross > rows["visits-48000"]["mean_score"]:
            lead = (
                f"With correction, 12k updates beat 48k standard updates "
                f"({cross:,.0f} vs {rows['visits-48000']['mean_score']:,.0f}). "
            )
        add(
            "Second training seed",
            lead
            + "At equal updates, the gains were "
            + " and ".join(checks)
            + " on 8,192 new deals with the Transformer.",
            "05",
        )
    if {"06", "07"} <= complete.keys():
        trials = [complete[key]["report"]["results"] for key in ("06", "07")]
        models = complete["06"]["report"]["settings"]["models"][1:]
        wins = [
            name
            for name in models
            if all(rows[f"{name}-24000"]["vs_control"][1] > 0 for rows in trials)
        ]
        timed = [
            name
            for name in models
            if all(
                any(
                    key.startswith(name + "-")
                    and "vs_time" in r
                    and r["vs_time"][1] > 0
                    for key, r in rows.items()
                )
                for rows in trials
            )
        ]

        def names(values):
            return ", ".join(NAMES[k] for k in values) or "none"

        detail = ""
        if "lines" in wins and all("mean_score" in r["lines-24000"] for r in trials):
            detail = (
                "Swipe lines averaged "
                + " and ".join(
                    f"{r['lines-24000']['mean_score']:,.0f} vs {r['standard-24000']['mean_score']:,.0f}"
                    for r in trials
                )
                + " at 24k updates, in about half the training time. "
            )
        add(
            "Architecture across two seeds",
            (
                detail
                or f"Challengers ahead of the Transformer on both runs at 24k updates — {names(wins)}. "
            )
            + f"Near the 12k control’s training time, both runs favored {names(timed)}. The timing comparison allows different update counts.",
            "06",
            "07",
        )
    elif "06" in complete:
        add("Architecture on one seed", complete["06"]["conclusion"], "06")
    if "02" in complete:
        add(
            "Faster search",
            "Optimized inference ran 1.17× as fast alone and 1.14× inside search, with identical predictions and visits on 8,192 boards. Adaptive search reached 2.30× but changed 233 moves. Its effect on game scores is still unknown.",
            "01",
            "02",
        )
    for key, job in complete.items():
        if key not in covered and job.get("conclusion"):
            add(job["title"], job["conclusion"], key)
    return findings
