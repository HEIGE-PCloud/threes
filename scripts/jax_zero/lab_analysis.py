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


def checkpoints(report):
    """Only multi-checkpoint reports list steps. Other jobs use a total."""
    steps = report.get("settings", {}).get("steps")
    return steps if isinstance(steps, (list, tuple)) else ()


def summarize(kind, report):
    steps = checkpoints(report)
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


def percent(delta, baseline):
    change = abs(delta / baseline)
    return f"{change:.0%}" if change >= 0.1 else f"{change:.1%}"


def short_answer(job):
    """Give each completed experiment one short answer, never the detailed report."""
    if job.get("tldr"):
        return job["tldr"]
    if job.get("report", {}).get("short_answer"):
        return job["report"]["short_answer"]
    study = job.get("study")
    rows = job.get("report", {}).get("results", {})
    uncertain = "Too close to tell."
    if study == "outcome-puct" and "milestone-quarter" in rows:
        delta, lo, hi = rows["milestone-quarter"]["vs_control"]
        if lo <= 0 <= hi:
            return "Too close to tell at one quarter of the usual exploration bonus."
        change = percent(delta, rows["milestone-base"]["mean_score"])
        return (
            ("Yes. Mean score rose " if lo > 0 else "No. Mean score fell ")
            + change
            + "."
        )
    if study == "depth-search" and "deep0-256" in rows:
        delta, lo, hi = rows["deep0-256"]["vs_control"]
        if lo <= 0 <= hi:
            return "Too close to tell at equal updates."
        change = percent(delta, rows["base0-256"]["mean_score"])
        return ("Yes. Up " if lo > 0 else "No. Down ") + change + " at equal updates."
    if study == "outcomes" and "multi-96000" in rows:
        delta, lo, hi = rows["multi-96000"]["vs_control"]
        if lo <= 0 <= hi:
            return "Too close to tell without search."
        change = percent(delta, rows["score-96000"]["mean_score"])
        return ("Yes. Up " if lo > 0 else "No. Down ") + change + " without search."
    if study in ("outcome-screen", "outcome-full") and "milestone" in rows:
        delta, lo, hi = rows["milestone"]["vs_control"]
        if lo <= 0 <= hi:
            return "No clear difference in mean score."
        change = percent(delta, rows["score"]["mean_score"])
        return (
            ("Yes. Mean score rose " if lo > 0 else "No. Mean score fell ")
            + change
            + "."
        )
    if study in ("weights", "weight-search", "full-search"):
        suffix = {"weights": "-96000", "weight-search": "0-32", "full-search": "0-256"}[
            study
        ]
        control = rows.get("wideq" + suffix)
        alternatives = [
            v for k, v in rows.items() if k.endswith(suffix) and k != "wideq" + suffix
        ]
        if control and alternatives and control["mean_score"]:
            other = max(alternatives, key=lambda r: r["mean_score"])
            delta, lo, hi = other["vs_control"]
            name = other["label"].split(" · ")[-1]
            if lo <= 0 <= hi:
                return f"Too close to tell between ¼ and {name} weight."
            which, ref = (other, control) if lo > 0 else (control, other)
            change = percent(delta, ref["mean_score"])
            winner = which["label"].split(" · ")[-1]
            loser = ref["label"].split(" · ")[-1]
            scope = " without search" if study == "weights" else ""
            return f"{winner} weight beat {loser} by {change}{scope}."
    if study == "rates" and "faster-192000" in rows:
        base = rows["rolling-192000"]["mean_score"]
        d, lo, hi = rows["faster-192000"]["vs_rolling"]
        if lo <= 0 <= hi:
            return uncertain
        return (
            ("Yes. Up " if lo > 0 else "No. Down ")
            + percent(d, base)
            + " at 4× the rate."
        )
    if study == "capacity" and "deep-96000" in rows:
        matched = next(
            (r for k, r in rows.items() if k.startswith("deep-") and "vs_time" in r),
            None,
        )
        if matched:
            d, lo, hi = matched["vs_time"]
            if lo <= 0 <= hi:
                return "Too close to tell at similar training time."
            change = percent(d, rows["base-48000"]["mean_score"])
            return (
                ("Yes. Up " if lo > 0 else "No. Down ")
                + change
                + " at similar training time."
            )
    if study == "speed" and "base" in rows:
        return (
            " · ".join(
                f"{rows[k]['label'].split(' · ')[-1]} {rows[k]['speedup']:.2f}×"
                for k in ("shallow", "base", "deep")
            )
            + " vs Transformer."
        )
    return "Awaiting review."


def overview(jobs):
    """Keep questions in completion order and link each answer to its evidence."""
    findings = []
    for job in sorted(jobs, key=lambda j: j.get("modified", 0), reverse=True):
        if "id" not in job:
            continue
        if job.get("state") == "complete":
            title = job.get("title") or job.get("question", "What did we learn?")
            findings.append(
                {"title": title, "text": short_answer(job), "ids": [job["id"]]}
            )
            if followup := job.get("followup"):
                findings.append(
                    {
                        "title": followup["question"],
                        "text": followup["answer"],
                        "ids": [job["id"]],
                    }
                )
        elif job.get("state") == "running" and job.get("kind") == "arch":
            report = job.get("report", {})
            rows = report.get("results", {})
            steps = [
                s
                for s in checkpoints(report)
                if f"lines-{s}" in rows and f"standard-{s}" in rows
            ]
            if not steps:
                continue
            step = max(steps)
            base = rows[f"standard-{step}"]["mean_score"]
            if base:
                ratio = rows[f"lines-{step}"]["mean_score"] / base
                findings.insert(
                    0,
                    {
                        "title": "How do swipe lines compare so far?",
                        "text": f"Interim. {ratio:.1f}× the Transformer’s score at {step // 1000}k updates.",
                        "ids": [job["id"]],
                        "interim": True,
                    },
                )
    return findings
