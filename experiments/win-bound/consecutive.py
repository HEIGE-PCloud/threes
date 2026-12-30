"""Check misses for a bonus following a forced edge insertion at k = 15."""

from functools import lru_cache
from pathlib import Path

from geometry import (
    CELLS, DOUBLE, MINORITY, PAIR, best, boards, directions, neighbors, signature, swipe
)


@lru_cache(None)
def hits(masks, output, gap, index=0, a=0, b=0):
    if index == 8:
        return 0
    if index == gap:
        choices = [0]  # both copies of the inserted rank were merged
    elif index == gap + 1:
        choices = [output]  # only that merge can supply the doubled rank
    else:
        choices = set(masks) | {0}
    score = 0
    for mask in choices:
        rest = list(masks)
        if mask and index != gap + 1:
            rest.remove(mask)
        gain = 0 if index < 2 else max(
            sum(bool(t & d) for t in (a, b, mask)) for d in (1, 2, 4, 8)
        )
        score = max(score, gain + hits(tuple(rest), output, gap, index + 1, b, mask))
    return score


def counts():
    edge = [i for i in CELLS if len(neighbors(i)) < 4]
    small = set()
    equal = set()
    for board in boards():
        if MINORITY in board and board.index(MINORITY) in edge:
            small.add(signature(board))
        if board.count(PAIR) == 2 and any(board[i] == PAIR for i in edge):
            actions = [swipe(board, lines) for lines in directions()]

            def mask(token):
                return sum(1 << i for i, group in enumerate(actions) if token in group)

            free = tuple(sorted(mask(t) for t in set.union(*actions) - {DOUBLE}))
            equal.add((free, mask(DOUBLE)))

    values = [18 - max(best(s, (True,) * 8, -1, -1) for s in small)]
    # -1 denotes a printed 3, immediately below the lowest bonus rank.
    for gap in range(-1, 8):
        values.append(18 - max(hits(free, out, gap) for free, out in equal))
    return values


if __name__ == "__main__":
    values = counts()
    print(f"Consecutive misses (small, 3, 6, ..., 768): {values}")
    assert Path(__file__).with_name("consecutive.rs").read_text() == f"{values}\n"
