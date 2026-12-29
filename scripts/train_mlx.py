# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Batch policy improvement on Apple Silicon. Rust handles chance nodes and play."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import time

import mlx.core as mx
import numpy as np


def replay(directory, raw):
    features = np.fromfile(directory / "features.bin", "<f4").reshape(-1, 72)
    labels = np.fromfile(directory / "labels.bin", "<i4").reshape(-1, 51)
    if raw:
        # Four bits for each tile (zero is empty), five visible counter
        # values and a constant. No layout features or Balanced residual.
        tiles = np.rint(features[:, 18:34] * 10).astype(np.uint8)
        bits = ((tiles[:, :, None] >> np.arange(4, dtype=np.uint8)) & 1)
        counts = features[:, 13:18].copy()
        features[:, :64] = bits.reshape(-1, 64)
        features[:, 64:69] = counts
        features[:, 69:] = (1, 0, 0)
    return mx.array(features), labels


def loss(weights, x, slots, action, risk, residual):
    # First row per example is the observed outcome. Remaining rows
    # describe every legal move and possible spawn, including losses.
    pred = mx.maximum(x @ weights[:72], 0) @ weights[72:].T
    logits = pred[:, 1:, 0] + x[:, 1:, 0] * residual
    scores = mx.where(slots < 0, -100., mx.maximum(logits.reshape(slots.shape), -99.))
    total = mx.where(slots == 0, 0., scores).sum(axis=2)
    count = (slots != 0).sum(axis=2)
    values = mx.where(count > 0, total / mx.maximum(count, 1), -1e6)
    policy = mx.logsumexp(values, axis=1) - mx.take_along_axis(values, action[:, None], axis=1)[:, 0]
    z = pred[:, 0, 1] - 2.
    return (policy + mx.logaddexp(z, 0.) - risk * z).mean()


@mx.compile
def update(weights, first, second, x, slots, action, risk, scale, residual):
    value, g = mx.value_and_grad(loss)(weights, x, slots, action, risk, residual)
    first = .9 * first + .1 * g
    second = .999 * second + .001 * g * g
    weights = weights - scale * first / (mx.sqrt(second) + 1e-8)
    return weights, first, second, value


def fit(weights, features, labels, epochs, rng, residual):
    first, second = mx.zeros_like(weights), mx.zeros_like(weights)
    step = 0
    # Most hints have at most four spawn outcomes per move. Avoid padding
    # the entire batch to twelve for the few multi-card bonus windows.
    bonus = (labels[:, 3:].reshape(-1, 4, 12)[:, :, 4] != 0).any(axis=1)
    for _ in range(epochs):
        batches = []
        for indices, size in [(np.flatnonzero(~bonus), 4), (np.flatnonzero(bonus), 12)]:
            rng.shuffle(indices)
            batches.extend((indices[i:i+512], size) for i in range(0, len(indices), 512))
        rng.shuffle(batches)
        for indices, size in batches:
            y = labels[indices]
            slots = y[:, 3:].reshape(-1, 4, 12)[:, :, :size]
            ids = np.column_stack((y[:, 0], slots.reshape(len(y), -1)))
            x = features[mx.array(np.maximum(ids - 1, 0))]
            step += 1
            scale = .004 * (1 - .999**step)**.5 / (1 - .9**step)
            weights, first, second, value = update(
                weights, first, second, x, mx.array(slots), mx.array(y[:, 1]),
                mx.array(y[:, 2].view("<f4")), mx.array(scale, mx.float32), residual)
            mx.eval(weights, first, second, value)
    return weights


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=6000)
    parser.add_argument("--rounds", type=positive, default=4)
    parser.add_argument("--games", type=positive, default=128)
    parser.add_argument("--epochs", type=positive, default=3)
    parser.add_argument("--depth", type=positive, default=2)
    parser.add_argument("--width", type=int, choices=[32,128], default=128)
    parser.add_argument("--raw", action="store_true", help="train on tile bits and counter only")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--teacher", type=Path, help="override the initial teacher only")
    initial.add_argument("--resume", type=Path, help="warm-start both teacher and student. Set --seed to the next unused seed.")
    parser.add_argument("--train", type=Path, default=Path("target/release/train"))
    args = parser.parse_args()
    residual = mx.array(0. if args.raw else 10., mx.float32)
    print(f"device={mx.default_device()} width={args.width} raw={args.raw}", flush=True)
    args.output.mkdir()
    rng = np.random.default_rng(args.seed)
    w = rng.uniform(-.25, .25, (74, args.width)).astype("<f4")
    w[-2:] = 0
    header = b"THREES03" if args.raw else b"THREES02"
    if args.resume:
        data = args.resume.read_bytes()
        if data[:8] != header or len(data) != 8 + w.nbytes:
            parser.error("checkpoint must match --width and --raw")
        blocks = np.frombuffer(data[8:], "<f4").reshape(-1, 74, 32)
        w = blocks.transpose(1, 0, 2).reshape(74, args.width)
    weights = mx.array(w)
    teacher = args.resume or args.teacher
    seed = args.seed
    for generation in range(1, args.rounds + 1):
        start = time.monotonic()
        with tempfile.TemporaryDirectory(dir=args.output) as temp:
            directory = Path(temp) / "replay"
            cmd = [args.train, directory, "--export", "--games", str(args.games),
                   "--depth", str(args.depth), "--seed", str(seed)]
            if teacher:
                cmd += ["--resume", teacher]
            subprocess.run(cmd, check=True)
            features, labels = replay(directory, args.raw)
        split = time.monotonic()
        weights = fit(weights, features, labels, args.epochs, rng, residual)
        data = np.asarray(weights).astype("<f4")
        if not np.isfinite(data).all():
            raise ValueError("nonfinite checkpoint")
        teacher = args.output / f"round-{generation:03}.bin"
        blocks = data.reshape(74, -1, 32).transpose(1, 0, 2)
        temp = teacher.with_suffix(".tmp")
        temp.write_bytes(header + blocks.tobytes())
        temp.replace(teacher)
        seed += args.games
        print(f"{teacher} positions={len(labels)} next_seed={seed} "
              f"generate={split-start:.2f}s fit={time.monotonic()-split:.2f}s", flush=True)
        del features, labels


if __name__ == "__main__":
    main()
