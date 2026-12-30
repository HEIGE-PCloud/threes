"""Sanity-check the published tables without JAX or the original checkpoints."""

import csv
from collections import defaultdict


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


games = {r["seed"]: r for r in read("games")}
cases = read("cases")
assert len(games) == 76 and sum(int(r["moves"]) for r in games.values()) == 27034
assert len(cases) == 112 and {c["seed"] for c in cases} == set(games)
assert [
    sum(int(c[k]) for c in cases) for k in ("peak", "first", "danger", "significant")
] == [76, 31, 42, 4]
actions = defaultdict(dict)
for r in read("actions"):
    actions[r["seed"], r["move"]][r["direction"]] = r
assert len(actions) == 112 and sum(map(len, actions.values())) == 376
first = {}
for c in cases:
    seed, move = c["seed"], c["move"]
    assert int(move) + int(c["moves_until_loss_inclusive"]) - 1 == int(
        games[seed]["moves"]
    )
    a = actions[seed, move]
    assert len(c["board"].split()) == 16
    for agent, col, total in [
        ("original", "visits256", 256),
        ("rebatched256", "rerun_visits256", 256),
        ("puct512", "visits512", 512),
        ("puct1024", "visits1024", 1024),
    ]:
        counts = [int(d[col]) for d in a.values()]
        assert int(a[c[agent]][col]) == max(counts) and sum(counts) == total
    diff = (int(a[c["rust"]]["survived"]) - int(a[c["original"]]["survived"])) / 48
    assert abs(diff - float(c["rust_minus_original"])) < 0.000006
    assert (diff > 0 and float(c["paired_p"]) < 0.05 / 112) == bool(
        int(c["significant"])
    )
    excess = float(a[c["original"]]["risk4"]) - min(
        float(x["risk4"]) for x in a.values()
    )
    assert (excess >= 0.099999) == bool(int(c["danger"]))
    if c["danger"] == "1" and seed not in first:
        assert games[seed]["first_10pp_risk"] == move
        first[seed] = c
assert len(first) == 35
for key in ["original", "rebatched256", "puct512", "puct1024", "rust"]:
    successes = sum(
        int(actions[c["seed"], c["move"]][c[key]]["survived"]) for c in first.values()
    )
    print(key, successes, "/", len(first) * 48)
