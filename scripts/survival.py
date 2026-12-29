# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Score raw policies on forced survival choices without giving the model the answer."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import zero


def merges(x, y):
    # Called on occupied cells. Ranks 1 and 2 combine, higher ranks must match.
    return (x + y == 3) | ((x == y) & (x >= 3))


def count_pairs(board):
    horizontal = merges(board[:, :, :-1], board[:, :, 1:])
    vertical = merges(board[:, :-1, :], board[:, 1:, :])
    return horizontal.sum((1, 2)) + vertical.sum((1, 2))


def loses_left(board, hints):
    # Exactly one horizontal pair on a full board: only its row slides and
    # only one spawn location is possible. Hints here are zero-based.
    result = board.copy()
    games, r, c = np.where(merges(board[:, :, :-1], board[:, :, 1:]))
    for j in range(3):
        chosen = c == j
        i = games[chosen]
        u = r[chosen]
        result[i, u, j] = np.maximum(3, board[i, u, j] + 1)
        result[i, u, j + 1 : 3] = board[i, u, j + 2 :]
        result[i, u, 3] = hints[i] + 1
    return (count_pairs(result) == 0) & (result.max(axis=(1, 2)) < 15)


def survival_cases(rows):
    boards = rows[:, :16].reshape(-1, 4, 4)
    # A known ordinary hint and only one merge eliminate spawn randomness.
    keep = (
        (rows[:, 16] < 3) & (boards.min(axis=(1, 2)) > 0) & (count_pairs(boards) == 1)
    )
    sample = rows[keep]
    boards = boards[keep].copy()
    vertical = merges(boards[:, :-1, :], boards[:, 1:, :]).any(axis=(1, 2))
    boards[vertical] = boards[vertical].transpose(0, 2, 1)
    left = loses_left(boards, sample[:, 16])
    right = loses_left(boards[:, :, ::-1], sample[:, 16])
    if np.any((left & right) & (sample[:, 31] != 1)) or np.any(
        ~(left | right) & (sample[:, 31] == 1) & (sample[:, 30] != 15)
    ):
        raise ValueError("replay conflicts with forced outcomes")
    keep = left ^ right
    # Direction order is Up, Down, Left, Right.
    fatal = np.where(vertical, 0, 2) + right.astype(int)
    return sample[keep], fatal[keep]


def evaluate(path, rows, fatal):
    model = zero.load(path)
    if not model.score:
        raise ValueError("expected a score checkpoint")
    hits = 0
    for i in range(0, len(rows), 2048):
        x = mx.array(rows[i : i + 2048, :26])
        logits, _ = zero.forward(model.weights, x, mx.array(model.normalize))
        # Match search's last-index tie break on equal softmax probabilities.
        best = 3 - np.asarray(mx.softmax(logits, axis=1))[:, ::-1].argmax(axis=1)
        hits += int((best == fatal[i : i + len(best)]).sum())
    return {"checkpoint": str(path), "fatal": hits, "rate": hits / len(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    rows, fatal = survival_cases(zero.read(args.replay, True))
    if not len(rows):
        parser.error("no forced survival choices")
    print(
        json.dumps(
            {
                "replay": str(args.replay),
                "choices": len(rows),
                "played_fatal": int((rows[:, 31] == 1).sum()),
                "policies": [evaluate(p, rows, fatal) for p in args.checkpoints],
            },
            indent=2,
        )
    )
