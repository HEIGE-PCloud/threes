"""Check how often visit leaders also have the highest mean return."""

import numpy as np
from branches import load

p = load()
r = p["risk4"]
i = np.arange(len(r))
best = np.where(r < 0, 2, r).min(1)


def risky(a):
    return r[i, a] - best >= 0.10 - 1e-8


for n in (256, 512, 1024):
    root = np.load(f"root{n}.npz")
    a = root["action"]
    visits = root["visits"]
    q = np.where(visits > 0, root["total"] / np.maximum(visits, 1), -np.inf)
    lead = q.argmax(1)
    safer = r[i, lead] < r[i, a] - 1e-8
    print(
        n,
        "visit-risk",
        sum(risky(a)),
        "other Q leader",
        sum(risky(a) & (lead != a)),
        "safer Q leader",
        sum(risky(a) & safer),
        "Q risk total",
        sum(risky(lead)),
        "one-visit Q picks",
        sum(visits[i, lead] == 1),
    )
    if n == 256:
        base = risky(p["action"])
        print(
            "original risky",
            sum(base),
            "stable",
            sum(base & (a == p["action"])),
            "stable with safer Q leader",
            sum(base & (a == p["action"]) & safer),
        )
        print(
            "prior likes original over Rust",
            sum(base & (p["prior"][i, p["action"]] > p["prior"][i, p["rust"]])),
            "median original visits",
            np.median(p["visits"][i, p["action"]][base]),
        )
prior = p["prior"][i, p["action"]]
mass = p["visits"][i, p["action"]] / 256
print(
    "risky original prior mean",
    prior[base].mean(),
    "visit mean",
    mass[base].mean(),
    "decrease",
    sum(base & (mass < prior)),
)
root = np.load("root256.npz")
v = root["visits"]
q = np.where(v > 0, root["total"] / np.maximum(v, 1), -np.inf)
lead = q.argmax(1)
first = np.array(
    [min(np.flatnonzero(base & (p["lane"] == x))) for x in np.unique(p["lane"][base])]
)
d = np.load("fresh.npz")
e = np.load("extra.npz")
rows, acts, alive, gain = [
    np.r_[d[k], e[k]] for k in ("index", "action", "alive", "gain")
]
for agent in [p["action"], root["action"], lead, p["rust"]]:
    mask = np.isin(rows, first) & (acts == agent[rows])
    assert sum(mask) == 48 * len(first)
    print(
        "first risky",
        sum(mask),
        "survival",
        alive[mask].mean(),
        "gain",
        gain[mask].mean(),
    )
