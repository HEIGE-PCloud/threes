"""Count scaled targets exactly and probe held-out corrections without new search."""

import jax
import numpy as np

from . import attention, v1
from . import v1_metrics as metrics


def prefixes(stream):
    """Completed but queued deals have no positions from the next collection."""
    ids = np.asarray(stream.stream.ids)
    moves = stream.history.tick - stream.history.starts
    starts = {str(int(k)): int(n) for k, n in zip(ids, moves, strict=True) if n}
    starts.update({str(int(e.game_id)): len(e.rows) for e in stream.ready})
    return starts


def split(episodes, starts):
    """Return training row count and held-out indices after the boundary."""
    count, offset, indices = 0, 0, []
    for game, size, _, _, _, _, held in episodes:
        first = starts.get(str(int(game)), 0)
        if not 0 <= first <= size:
            raise ValueError("invalid move count at search switch")
        if held:
            indices.append(np.arange(offset + first, offset + size))
            offset += size
        else:
            count += size - first
    return int(count), np.concatenate(indices)


def record(root, out, g, boundary, window, starts, pools):
    # Preserve the exact switch point in the first new generation. It is
    # hashed and archived even after the original parent stream is pruned.
    first = boundary + 1
    if g == first:
        v1.save(out / "prefixes.json", starts)
        original = starts
    else:
        original = v1.read(v1.folder(root, first) / "prefixes.json")
    episodes = np.load(out / "episodes.npy", allow_pickle=False)
    scaled, _ = split(episodes, original)
    _, fresh = split(episodes, starts)
    previous = sum(
        v1.read(v1.folder(root, i) / "metrics.json")["scaled_positions"]
        for i in range(max(first, g - window + 1), g)
    )
    total = sum(map(len, pools))
    if not 0 <= scaled <= len(pools[-1]) or not 0 <= previous + scaled <= total:
        raise ValueError("inconsistent scaled replay count")
    return {
        "scaled_positions": scaled,
        "scaled_group_fraction": scaled / len(pools[-1]),
        "scaled_replay_fraction": (previous + scaled) / total,
    }, fresh


def predict(weights, rows):
    # Fixed input shape to avoid compiling for each new group size.
    n = len(rows)
    padded = rows[np.arange(16384) % n]
    p, gain = jax.device_get(metrics.scalar_predict(attention.mixed(weights), padded))
    return p[:n], gain[:n]


def prepare(weights, held, indices, seed):
    if not len(indices):
        return None
    if len(indices) > 16384:
        indices = np.random.default_rng(seed).choice(indices, 16384, replace=False)
    rows = held[indices]
    return rows, predict(weights, rows)[0]


def summarize(rows, before, after, gain):
    # Exclude tied targets. Compare greedy decisions, never sampled actions.
    target = rows[:, 26:30]
    unique = (target == target.max(1, keepdims=True)).sum(1) == 1
    correct = target.argmax(1)
    old = before.argmax(1) == correct
    new = after.argmax(1) == correct
    changed = unique & ~old
    rank = rows[:, :16].max(1)
    stages = {}
    for label, mask in (
        ("opening", rank < 10),
        ("middle", (rank >= 10) & (rank < 12)),
        ("late", rank >= 12),
    ):
        if mask.any():
            stages[label] = {
                "n": int(mask.sum()),
                "predicted": float(gain[mask].mean()),
                "actual": float(rows[mask, 33].mean()),
            }
    return {
        "positions": len(rows),
        "unique": int(unique.sum()),
        "disagreements": int(changed.sum()),
        "learned": int((changed & new).sum()),
        "lost": int((unique & old & ~new).sum()),
        "gain": stages,
    }


def finish(weights, probe):
    rows, before = probe
    return summarize(rows, before, *predict(weights, rows))
