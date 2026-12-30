"""Verify the guaranteed number of misses inside each subset of ranks."""

from itertools import permutations
from pathlib import Path

from geometry import DOUBLE, PAIR, best, boards, directions, signature, swipe


def counts(w, signatures):
    scores = []
    for mask in range(1 << (w + 2)):
        subset = tuple(bool(mask & (1 << i)) for i in range(w + 2))
        outcomes = sum(sum(subset[j:j+3]) for j in range(w))
        hits = max(best(s, subset, -1, -1) for s in signatures)
        scores.append(outcomes - hits)
    best.cache_clear()
    return scores


def split_maximum():
    # For X >= 2048, k=15, M=3072 the only possible merge makes 6144.
    # Ignore all copies of the largest tile and its output for matching.
    shapes = set()
    for board in boards():
        if PAIR not in board:
            continue
        actions = [swipe(board, lines) - {PAIR, DOUBLE} for lines in directions()]
        ids = set.union(*actions)
        shapes.add(min(
            tuple(sorted(sum(1 << i for i, s in enumerate(order) if t in s)
                         for t in ids))
            for order in permutations(actions)
        ))
    return 15 - max(best(s, (True,) * 7, -1, -1) for s in shapes)


def source():
    signatures = {signature(board) for board in boards()}
    lines = ["["]
    for w in range(2, 7):
        values = counts(w, signatures)
        lines.append("    &[")
        for i in range(0, len(values), 16):
            lines.append("        " + ", ".join(map(str, values[i:i+16])) + ",")
        lines.append("    ],")
    return "\n".join(lines + ["]", ""])


if __name__ == "__main__":
    assert split_maximum() == 3
    print("Verified at least 3 misses in 15 outcomes for the split maximum")
    assert source() == Path(__file__).with_name("subsets.rs").read_text()
    print("Verified 496 subsets of bonus ranks")
