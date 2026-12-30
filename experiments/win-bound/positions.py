"""Certify rank-specific limits on matches at 15 required cells.

Keep the positions and values of the split pair, its possible third copy,
and the output of the merge across all four swipes. See positions.md.
"""

from functools import lru_cache
from itertools import permutations
from pathlib import Path

from geometry import DOUBLE, EMPTY, PAIR, boards, directions, swipe


def shapes():
    for board in boards():
        moves = [swipe(board, lines) for lines in directions()]
        if not any(moves):
            continue
        free = set.union(*moves) - {PAIR, DOUBLE}
        copies = board.count(PAIR) or (0 if EMPTY in board else 1)

        def describe(order):
            def mask(token):
                return sum(1 << i for i, group in enumerate(order) if token in group)

            return copies, mask(PAIR), mask(DOUBLE), tuple(sorted(map(mask, free)))

        yield min(map(describe, permutations(moves)))


@lru_cache(None)
def optimize(masks, ranks, a=-1, b=-1):
    """Fill the remaining ranks. A fixed mask never consumes a free mask."""
    if not ranks:
        return 0
    best = 0
    free = ranks[0] == -1
    choices = set(masks) | {0} if free else [ranks[0]]
    for choice in choices:
        rest = list(masks)
        if choice and free:
            rest.remove(choice)
        gain = 0 if a < 0 else max(
            sum(bool(u & d) for u in (a, b, choice)) for d in (1, 2, 4, 8)
        )
        best = max(best, gain + optimize(tuple(rest), ranks[1:], b, choice))
    return best


def assignments(x, m, patterns):
    # Rank i is worth 2 << i units. Initially all present candidates
    # are freely assignable. Missing ones are never available to match.
    n = m.bit_length() - 4
    slots = [-1 if x & (2 << i) else 0 for i in range(n)]
    for copies, half, out, free in patterns:
        if copies < 2:
            # One hole, or a printed 3 split into a 1 and a 2.
            if x >= 2 * m or (copies == 1 and x % 2 == 0):
                continue
            yield free, tuple(slots)
            continue
        for j in range(11):
            t = 1 << j
            if not x & (2 * t) or bool(x & t) != (copies == 3):
                continue
            # Replace 2t with t,t on the pre-swipe board.
            before = (x ^ (2 * t)) | t
            if before.bit_length() != m.bit_length():
                continue
            ranks = slots.copy()
            if 0 < j <= n:
                ranks[j - 1] = half
            if j < n:
                ranks[j] = out
            yield free, tuple(ranks)


def table():
    patterns = set(shapes())
    rows = []
    for gap in [0] + [1 << j for j in range(12)]:
        x = 4095 - gap
        highest = 1 << (x.bit_length() - 1)
        row = []
        for m in (highest // 2, highest):
            windows = m.bit_length() - 6
            hits = max(optimize(*args) for args in assignments(x, m, patterns))
            row.append(3 * windows - hits)
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = table()
    source = "[\n" + "".join(f"    {row},\n" for row in rows) + "]\n"
    assert source == Path(__file__).with_name("positions.rs").read_text()
    print("Verified the positions of the split pair and its output in 26 rank cases")
