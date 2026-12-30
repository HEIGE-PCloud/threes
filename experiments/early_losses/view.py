"""Build a standalone, local inspection table from the two audit CSVs."""

import csv
import json
from pathlib import Path

cases = {}
with Path("cases.csv").open() as f:
    for row in csv.DictReader(f):
        cases[row["seed"], row["move"]] = dict(row, actions=[])
with Path("actions.csv").open() as f:
    for row in csv.DictReader(f):
        cases[row["seed"], row["move"]]["actions"].append(row)
assert all(len(c["actions"]) >= 2 for c in cases.values())
data = sorted(cases.values(), key=lambda c: -float(c["rust_minus_original"]))
template = Path(__file__).with_name("inspect.html").read_text()
Path("early-loss-review.html").write_text(
    template.replace("/*CASES*/", json.dumps(data).replace("<", "\\u003c"))
)
