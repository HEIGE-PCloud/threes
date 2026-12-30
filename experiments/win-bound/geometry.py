"""Certify a minimum number of losing (bonus window, candidate) pairs.

Run with assertions enabled. See prefix.md for the reduction to these boards.
All numbers below are *identities*, not printed tile values.
"""

from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path

CELLS = range(16)
EMPTY = -1
PAIR, DOUBLE = 16, 17
MINORITY, MAJORITY, THREE = 18, 19, 20


def neighbors(i):
    return [j for j in CELLS if abs(i // 4 - j // 4) + abs(i % 4 - j % 4) == 1]


def directions():
    for step in (1, 4):
        lines = [[(5 - step) * i + j * step for j in range(4)] for i in range(4)]
        yield lines
        yield [line[::-1] for line in lines]


def swipe(board, lines):
    # Inspect each line once from the destination end, as in Board::swipe.
    cells = board.copy()
    spawns = set()
    for line in lines:
        for i, j in zip(line, line[1:]):
            dest, src = cells[i], cells[j]
            if src == EMPTY:
                continue
            if dest == EMPTY:
                cells[i] = src
            elif dest == src == PAIR:
                cells[i] = DOUBLE
            elif {dest, src} == {MINORITY, MAJORITY}:
                cells[i] = THREE
            else:
                continue
            cells[j] = EMPTY
            spawns.add(line[-1])
    if not spawns:
        return set()
    (spawn,) = spawns
    assert cells[spawn] == EMPTY and cells.count(EMPTY) == 1
    assert cells.count(PAIR) <= 1 and MINORITY not in cells
    return {cells[i] for i in neighbors(spawn) if cells[i] < MINORITY}


def boards():
    # Distinct placeholders may represent any candidate, even if actually small.
    for i in CELLS:
        board = list(CELLS)
        board[i] = EMPTY
        yield board
        # A 3 was split. Only the majority smalls next to the minority can
        # merge in this swipe. Give the others distinct free placeholders.
        for count in range(1, len(neighbors(i)) + 1):
            for positions in combinations(neighbors(i), count):
                board = list(CELLS)
                board[i] = MINORITY
                for j in positions:
                    board[j] = MAJORITY
                yield board
    # A higher tile was split. Its half may already have been present.
    for copies in (2, 3):
        for positions in combinations(CELLS, copies):
            board = list(CELLS)
            for j in positions:
                board[j] = PAIR
            yield board


def signature(board):
    # One mask per distinct identity, indicating which actions can rescue it.
    # Directions are interchangeable when maximizing over actions per hint.
    actions = [swipe(board, lines) for lines in directions()]
    ids = set.union(*actions)
    return min(
        tuple(sorted(sum(1 << i for i, group in enumerate(order) if x in group)
                     for x in ids))
        for order in permutations(actions)
    )


@lru_cache(None)
def best(masks, remaining, a, b):
    """Assign consecutive candidates to distinct identities or no match.

    remaining is a tuple of booleans for ranks still to assign. a,b are the
    previous two masks. A sentinel of -1 skips scoring until we have
    assigned the first three candidates.
    """
    if not remaining:
        return 0
    result = 0
    for mask in set(masks) | {0} if remaining[0] else [0]:
        rest = list(masks)
        if mask:
            rest.remove(mask)
        hits = 0 if a < 0 else max(
            sum(bool(m & direction) for m in (a, b, mask)) for direction in (1, 2, 4, 8)
        )
        result = max(result, hits + best(tuple(rest), remaining[1:], b, mask))
    return result


def row(signatures, windows):
    n = windows + 2
    # First column allows every rank. The others omit one rank, lowest first.
    result = []
    for missing in range(-1, n):
        available = tuple(i != missing for i in range(n))
        hits = max(best(s, available, -1, -1) for s in signatures)
        result.append(3 * windows - hits)
    return result


if __name__ == "__main__":
    patterns = list(boards())
    signatures = {signature(board) for board in patterns}
    print(f"{len(patterns)} patterns, {len(signatures)} distinct signatures")
    rows = [row(signatures, w) for w in range(2, 7)]
    for w, values in enumerate(rows, 2):
        print(f"{w} windows: {values}")
    table = "[\n" + "".join(f"    &{r},\n" for r in rows) + "]\n"
    assert table == Path(__file__).with_name("misses.rs").read_text()
