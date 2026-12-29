# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Residual policy and outcome prediction for the Rust stochastic search."""

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

# Geometric spacing gives fine resolution for small merges and covers even
# a board full of the highest tile. Interpolate in points, not log points.
SUPPORT = np.array([0] + [3 * 2**i for i in range(24)], dtype="f")
DEFAULT_DISCOUNT = 0.98
SCORE_OUTPUTS = 12 + 2 * len(SUPPORT)
SCORE_HEADER = b"THRSP01\n"


@dataclass
class Model:
    weights: list
    normalize: bool
    final_score: bool = False
    discount: float = DEFAULT_DISCOUNT

    @property
    def architecture(self):
        # MLX uses OHWI kernels. Old dense checkpoints have rank-two weights.
        return "cnn" if self.weights[0].ndim == 4 else "mlp"

    @property
    def score(self):
        return self.weights[-1].size == SCORE_OUTPUTS


def initialize(seed, width=384, blocks=3, normalize=False, score=False):
    rng = np.random.default_rng(seed)
    outputs = SCORE_OUTPUTS if score else 12
    sizes = [16 * 16 + 16 + 5] + [width] * (1 + 2 * blocks) + [outputs]
    params = []
    for i, (n, m) in enumerate(itertools.pairwise(sizes)):
        scale = (2 / n) ** 0.5 if i < len(sizes) - 2 else 0.005
        params.extend(
            [mx.array(rng.normal(size=(n, m)).astype("f") * scale), mx.zeros((m,))]
        )
    if score:
        params[-1] = score_bias()
    return Model(params, normalize)


def score_bias():
    # A uniform distribution over exponentially spaced bins predicts
    # millions of points before training and hides all immediate rewards.
    k = np.arange(len(SUPPORT), dtype="f")
    bias = np.concatenate(
        [np.zeros(12, dtype="f"), -0.12 * (k - 6) ** 2, -0.12 * (k - 9) ** 2]
    )
    return mx.array(bias)


def initialize_cnn(seed):
    """Small residual network for score self-play. All filters start from scratch."""
    rng = np.random.default_rng(seed)
    params = []

    def weight(shape, fan_in, scale=None):
        std = (2 / fan_in) ** 0.5 if scale is None else scale
        return mx.array(rng.normal(0, std, shape).astype("f"))

    def conv(channels):
        params.extend([weight((32, 3, 3, channels), 9 * channels), mx.zeros((32,))])

    conv(16)
    params.append(weight((21, 32), 21))  # Shared hint and counter projection
    for _ in range(4):
        conv(32)
    params.extend([weight((32, 8), 32), mx.zeros((8,))])
    params.extend([weight((128, 128), 128), mx.zeros((128,))])
    params.extend([weight((128, SCORE_OUTPUTS), 128, 0.005), score_bias()])
    return Model(params, False)


def cnn_forward(params, encoded, counters):
    board = encoded[:, :16, :].reshape(-1, 4, 4, 16).astype(mx.float32)
    context = mx.concatenate([encoded[:, 16, :].astype(mx.float32), counters], axis=1)

    def conv(i, x):
        return mx.conv2d(x, params[i], padding=1) + params[i + 1]

    def activate(x):
        return mx.maximum(mx.fast.layer_norm(x, None, None, 1e-5), 0)

    h = conv(0, board) + (context @ params[2])[:, None, None, :]
    for i in (3, 7):
        h = h + conv(i + 2, activate(conv(i, activate(h))))
    # A pointwise projection keeps all sixteen locations for directional readout.
    cells = activate(h) @ params[11] + params[12]
    hidden = activate(cells.reshape(-1, 128) @ params[13] + params[14])
    return hidden @ params[15] + params[16]


def prior_logits(x, normalize):
    prior = x[:, 22:26]
    legal = prior > -1000
    count = mx.maximum(legal.sum(axis=1, keepdims=True), 1)
    mean = mx.where(legal, prior, 0.0).sum(axis=1, keepdims=True) / count
    centered = mx.where(legal, prior - mean, 0.0)
    std = mx.sqrt((centered**2).sum(axis=1, keepdims=True) / count)
    scaled = centered / mx.maximum(std, 1.0)
    return mx.where(legal, mx.where(normalize, scaled, prior), -1000.0)


def forward(params, x, normalize):
    # Raw tile and hint categories, with 5 public counter features.
    ids = x[:, :17].astype(mx.int32)
    encoded = ids[:, :, None] == mx.arange(16)
    if params[0].ndim == 4:
        y = cnn_forward(params, encoded, x[:, 17:22])
    else:
        encoded = encoded.reshape(x.shape[0], -1)
        h = mx.concatenate([encoded, x[:, 17:22]], axis=1).astype(mx.float32)

        def layer(i, h):
            return h @ params[i] + params[i + 1]

        def norm(h):
            return mx.fast.layer_norm(h, None, None, 1e-5)

        # Normalization does not bound the residual addition. Keep both
        # training and inference in FP32, including the skip path.
        h = layer(0, h)
        for i in range(2, len(params) - 2, 4):
            residual = mx.maximum(layer(i, norm(h)), 0)
            h = h + layer(i + 2, residual)
        y = layer(-2, norm(h)).astype(mx.float32)
    # Score models never need the legacy heuristic or its normalization.
    raw = y[:, :4]
    if y.shape[1] != SCORE_OUTPUTS:
        raw = raw + prior_logits(x, normalize)
    logits = mx.where(x[:, 22:26] > -1000, raw, -1e6)
    return logits, y[:, 4:]


def score_targets(points):
    # Linear interpolation on adjacent atoms preserves the expected score.
    atoms = mx.array(SUPPORT)
    delta = atoms[1:] - atoms[:-1]
    left = mx.concatenate([delta[:1], delta])
    right = mx.concatenate([delta, delta[-1:]])
    gap = mx.clip(points, 0.0, float(SUPPORT[-1]))[:, None] - atoms
    return mx.maximum(0.0, 1.0 - mx.abs(gap) / mx.where(gap < 0.0, left, right))


def score_loss(logits, points):
    return mx.logsumexp(logits, axis=1) - (score_targets(points) * logits).sum(axis=1)


def loss(params, rows, normalize, teacher=()):
    logits, y = forward(params, rows, normalize)
    pi = rows[:, 26:30]
    if teacher:
        # Only the student is differentiated. The teacher sees the same
        # transformed public observation, never the outcome labels.
        teacher_logits, teacher_y = forward(teacher, rows[:, :26], normalize)
        pi = 0.75 * pi + 0.25 * mx.softmax(teacher_logits, axis=1)
    ce = mx.logsumexp(logits, axis=1) - (logits * pi).sum(axis=1)
    # Undiscounted terminal outcomes for 192 through 12288. A short-term
    # survival target adds resolution when two positions have similar chances.
    reached = rows[:, 30:31] >= mx.arange(9, 16)
    survive = (rows[:, 31:32] > 50) | (rows[:, 30:31] == 15)
    targets = mx.concatenate([reached, survive], axis=1).astype(mx.float32)
    aux = y[:, :8]
    bce = mx.logaddexp(aux, 0.0) - targets * aux
    if params[-1].size == SCORE_OUTPUTS:
        gain = score_loss(y[:, 8 : 8 + len(SUPPORT)], rows[:, 33])
        if teacher:
            student = y[:, 8 : 8 + len(SUPPORT)]
            target = mx.softmax(teacher_y[:, 8 : 8 + len(SUPPORT)], axis=1)
            soft = mx.logsumexp(student, axis=1) - (target * student).sum(axis=1)
            gain = 0.75 * gain + 0.25 * soft
        final = score_loss(y[:, 8 + len(SUPPORT) :], rows[:, 32])
        return (ce + gain + 0.5 * final + 0.25 * bce.mean(axis=1)).mean()
    return (ce + bce[:, :6].mean(axis=1) + bce[:, 6] + 0.5 * bce[:, 7]).mean()


@mx.compile
def update(params, first, second, rows, scale, normalize, teacher=()):
    cost, grad = mx.value_and_grad(loss)(params, rows, normalize, teacher)
    norm = mx.sqrt(sum((g * g).sum() for g in grad))
    grad = [g / mx.maximum(1.0, norm) for g in grad]
    first = [0.9 * m + 0.1 * g for m, g in zip(first, grad)]
    second = [0.999 * v + 0.001 * g * g for v, g in zip(second, grad)]
    params = [
        w - scale * m / (mx.sqrt(v) + 1e-8) for w, m, v in zip(params, first, second)
    ]
    return params, first, second, cost, norm


def symmetries(columns=32):
    # Each entry maps destination indices back to source indices.
    grid = np.arange(16).reshape(4, 4)
    dirs = np.array([0, 1, 2, 3])
    out = []
    for _ in range(4):
        for cells, actions in [(grid, dirs), (grid[:, ::-1], dirs[[0, 1, 3, 2]])]:
            order = np.arange(columns)
            order[:16] = cells.ravel()
            order[22:26] = 22 + actions
            order[26:30] = 26 + actions
            out.append(order)
        grid = np.rot90(grid)
        dirs = dirs[[3, 2, 0, 1]]
    return np.stack(out)


def read(path, score=False):
    with Path(path).open("rb") as f:
        if (f.read(len(SCORE_HEADER)) == SCORE_HEADER) != score:
            raise ValueError(f"wrong replay format in {path}")
    rows = np.memmap(
        path, dtype="<f4", mode="r", offset=len(SCORE_HEADER) if score else 0
    ).reshape(-1, 34 if score else 32)
    if rows[-1, 31] != 1:
        raise ValueError(f"incomplete episode in {path}")
    return rows


def save(model, path):
    weights = {str(i): np.asarray(w) for i, w in enumerate(model.weights)}
    weights["normalize"] = np.array(model.normalize)
    weights["final_score"] = np.array(model.final_score)
    weights["discount"] = np.array(discount_factor(model.discount))
    if not all(np.isfinite(w).all() for w in weights.values()):
        raise ValueError("nonfinite model")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **weights)
    tmp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        arrays = [f[str(i)] for i in range(sum(k.isdigit() for k in f.files))]
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError(f"invalid checkpoint {path}")
        return Model(
            [mx.array(a, mx.float32) for a in arrays],
            bool(f.get("normalize", False)),
            bool(f.get("final_score", False)),
            discount_factor(f.get("discount", DEFAULT_DISCOUNT)),
        )


def discount_factor(value):
    gamma = float(value)
    if not 0 <= gamma <= 1:
        raise ValueError("discount must be in [0, 1]")
    return gamma


def relabel(rows, discount):
    """Rebuild gain targets in a private copy, walking all games backwards."""
    gamma = np.float32(discount_factor(discount))
    result = np.array(rows, copy=True)
    ends = np.flatnonzero(result[:, 31] == 1)
    if not len(ends) or ends[-1] != len(rows) - 1:
        raise ValueError("incomplete score replay")
    starts = np.r_[0, ends[:-1] + 1]
    if not np.array_equal(result[starts, 31], ends - starts + 1):
        raise ValueError("inconsistent episode lengths")
    points = np.array(
        [0, 0, 0] + [3 ** (r - 2) for r in range(3, 16)], dtype=np.float32
    )
    scores = points[result[:, :16].astype(np.int32)].sum(axis=1)
    after = np.roll(scores, -1)
    after[ends] = result[ends, 32]
    gains = after - scores
    future = np.zeros(len(ends), dtype=np.float32)
    active = np.arange(len(ends))
    for offset in range(int((ends - starts).max()) + 1):
        active = active[ends[active] - offset >= starts[active]]
        i = ends[active] - offset
        future[active] = gains[i] + gamma * future[active]
        result[i, 33] = future[active]
    return result


def fit(
    model, sources, steps, seed, lr, batch=2048, *, relabel_gains=False, teacher=None
):
    if teacher is not None and (
        not teacher.score
        or not model.score
        or teacher.final_score
        or model.final_score
        or teacher.discount != model.discount
    ):
        raise ValueError("distillation needs matching discounted score models")
    # Sample a fixed mixture from disk-backed trajectories. Sample uniform
    # positions inside each source. Reset Adam at generation boundaries.
    rng = np.random.default_rng(seed)
    params = model.weights
    normalize = mx.array(model.normalize)
    first = [mx.zeros_like(p) for p in params]
    second = [mx.zeros_like(p) for p in params]
    replay = []
    for path, fraction in sources:
        rows = read(path, model.score)
        if relabel_gains:
            rows = relabel(rows, model.discount)
        replay.append((rows, fraction))
    counts = [int(batch * f) for _, f in replay]
    counts[0] += batch - sum(counts)
    assert min(counts) > 0
    permutations = symmetries(34 if model.score else 32)
    start = time.monotonic()
    for step in range(1, steps + 1):
        data = np.concatenate(
            [
                pool[rng.integers(len(pool), size=n)]
                for (pool, _), n in zip(replay, counts)
            ]
        )
        # The legacy teacher favors one corner. Pure self-play uses all eight transforms uniformly.
        if model.score or rng.integers(2):
            data = data[:, permutations[rng.integers(8)]]
        scale = (
            lr * (1 - 0.999**step) ** 0.5 / (1 - 0.9**step) * (1 - 0.8 * step / steps)
        )
        params, first, second, cost, grad_norm = update(
            params,
            first,
            second,
            mx.array(data),
            mx.array(scale, mx.float32),
            normalize,
            teacher.weights if teacher is not None else (),
        )
        mx.eval(params, first, second, cost, grad_norm)
        if not np.isfinite(cost.item()) or not np.isfinite(grad_norm.item()):
            raise FloatingPointError(
                f"step {step}: loss={cost.item()} gradient norm={grad_norm.item()}"
            )
        if step in (1, steps) or step % 500 == 0:
            print(
                f"step={step}/{steps} samples={step * batch} loss={cost.item():.5f} grad_norm={grad_norm.item():.4f} "
                f"elapsed={time.monotonic() - start:.1f}s",
                flush=True,
            )
    return Model(params, model.normalize, model.final_score, model.discount)


def bootstrap(args):
    args.output.mkdir()
    params = initialize(args.seed, normalize=args.normalize_prior)
    print(
        f"device={mx.default_device()} parameters={sum(p.size for p in params.weights)}",
        flush=True,
    )
    for stage in range(args.stages):
        params = fit(
            params,
            [(args.expert, 1.0)],
            args.steps,
            args.seed + stage,
            0.0007 / (stage + 1),
        )
        save(params, args.output / f"bootstrap-{stage + 1:02}.npz")


def prediction(params, x, normalize, final_score=False):
    logits, outcomes = forward(params, x, normalize)
    if params[-1].size == SCORE_OUTPUTS:
        head = mx.where(
            mx.array(final_score),
            outcomes[:, 8 + len(SUPPORT) :],
            outcomes[:, 8 : 8 + len(SUPPORT)],
        )
        dist = mx.softmax(head, axis=1)
        value = (dist * mx.array(SUPPORT)).sum(axis=1, keepdims=True)
        return mx.concatenate([mx.softmax(logits, axis=1), value], axis=1)
    p = mx.sigmoid(outcomes)
    # Keep the final merge as the dominant objective. The other outcomes
    # distinguish states while wins from a normal deal are still rare.
    v = 0.55 * p[:, 6] + 0.25 * p[:, :6].mean(axis=1) + 0.20 * p[:, 7]
    return mx.concatenate([mx.softmax(logits, axis=1), v[:, None]], axis=1)


predict = mx.compile(prediction)


DEFER = 1 << 31  # Must match the pipeline packet flag in Rust.


def inference_size(n, compact):
    # Bound graph specializations while avoiding jumps like 1025 -> 2048.
    if not compact or n <= 256:
        return 1 << max(5, (n - 1).bit_length())
    return ((n + 127) // 128) * 128


def play(
    params,
    path,
    seed,
    games,
    simulations,
    batch,
    practice=None,
    explore=False,
    *,
    pipeline=False,
):
    import subprocess

    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    cmd = [
        "target/release/zero_search",
        tmp,
        "--games",
        str(games),
        "--seed",
        str(seed),
        "--simulations",
        str(simulations),
        "--batch",
        str(batch),
    ]
    if params.score:
        cmd.append("--score")
        if params.final_score:
            cmd.append("--final-score")
        elif params.discount != DEFAULT_DISCOUNT:
            cmd.extend(["--discount", str(discount_factor(params.discount))])
    if practice is not None:
        cmd.extend(["--practice", str(practice)])
    if explore:
        cmd.append("--explore")
    if pipeline:
        cmd.append("--pipeline")
    start = time.monotonic()
    calls = leaves = padded_leaves = 0
    last_update = start
    # Freeze one set of weights per Rust process. Reuse a contiguous input
    # buffer. Padding is ignored because all operations are row independent.
    norm = mx.array(params.normalize)
    infer = mx.compile(
        lambda x: prediction(params.weights, x, norm, params.final_score)
    )
    # Different matrix shapes can change FP32 rounding. Preserve the
    # original power-of-two shapes on all evaluation and legacy runs.
    compact = params.score and explore
    inputs = np.zeros((inference_size(min(batch, games), compact), 26), dtype="<f4")
    buffers = [inputs, np.zeros_like(inputs)] if pipeline else [inputs]
    pending = None
    overlapped = 0

    def send(writer, result, count):
        reply = np.asarray(result)[:count]
        if not np.isfinite(reply).all():
            raise FloatingPointError(f"nonfinite inference at batch {calls}")
        writer.write(memoryview(reply).cast("B"))
        writer.flush()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as rust:
        while True:
            header = rust.stdout.read(4)
            if len(header) != 4:
                raise RuntimeError("search exited before the final packet")
            n = int.from_bytes(header, "little")
            deferred = bool(n & DEFER)
            n &= ~DEFER
            if deferred and not pipeline:
                raise RuntimeError("unexpected pipelined request")
            if not deferred and pending is not None:
                raise RuntimeError("missing pipeline drain")
            if n == 0:
                if not deferred:
                    break
                if pending is None:
                    raise RuntimeError("unexpected pipeline drain")
                send(rust.stdin, *pending)
                pending = None
                continue
            if n > min(batch, games):
                raise RuntimeError("oversize leaf batch")
            inputs = buffers[calls % len(buffers)]
            buffer = memoryview(inputs).cast("B")
            size = n * 26 * 4
            if rust.stdout.readinto(buffer[:size]) != size:
                raise RuntimeError("truncated leaf batch")
            padded = inference_size(n, compact)
            result = infer(mx.array(inputs[:padded]))
            if deferred:
                mx.async_eval(result)
                if pending is not None:
                    send(rust.stdin, *pending)
                pending = result, n
                overlapped += 1
            else:
                send(rust.stdin, result, n)
            padded_leaves += padded
            calls += 1
            leaves += n
            if calls % 4096 == 0 and time.monotonic() - last_update >= 60:
                last_update = time.monotonic()
                elapsed = last_update - start
                print(
                    f"{path} elapsed={elapsed:.0f}s calls={calls} leaves={leaves} leaves_per_second={leaves / elapsed:.0f}",
                    flush=True,
                )
        if rust.wait():
            raise RuntimeError("search failed")
    rows = read(tmp, params.score)
    ends = rows[rows[:, 31] == 1, 30]
    if len(ends) != games:
        raise RuntimeError("episode count mismatch")
    tmp.replace(path)
    hits = [int(np.sum(ends >= rank)) for rank in range(12, 16)]
    result = {
        "path": str(path),
        "seed": seed,
        "games": games,
        "practice": practice,
        "simulations": simulations,
        "positions": len(rows),
        "reached": hits,
        "wins": hits[-1],
        "win_rate": hits[-1] / games,
        "calls": calls,
        "leaves": leaves,
        "padded_leaves": padded_leaves,
        "pipeline": pipeline,
        "deferred_batches": overlapped,
        "seconds": round(time.monotonic() - start, 2),
    }
    if params.score:
        result["reward"] = "final" if params.final_score else "discounted"
        result["discount"] = 1.0 if params.final_score else params.discount
        result.update(score_metrics(rows))
    print(json.dumps(result), flush=True)
    return result


def score_metrics(rows):
    final = rows[rows[:, 31] == 1, 32]
    return {
        "mean_score": float(final.mean(dtype=np.float64)),
        "median_score": float(np.median(final)),
        "max_score": int(final.max()),
        "mean_moves": len(rows) / len(final),
        "root_coverage": float(
            np.mean(((rows[:, 26:30] > 0) == (rows[:, 22:26] > -1000)).all(1))
        ),
    }


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive number")
    return n


def train(args):
    # One committed state per generation. Current and previous two
    # generations stay in the training distribution along with the expert.
    directory = args.output
    settings = {
        k: str(v)
        for k, v in vars(args).items()
        if k not in ("run", "output", "rounds", "resume")
    }
    manifest = directory / "settings.json"
    if args.resume:
        if json.loads(manifest.read_text()) != settings:
            raise ValueError(
                "resume requires the same input files, seeds and search settings"
            )
    else:
        directory.mkdir()
        manifest.write_text(json.dumps(settings, indent=2))
    params = load(args.model)
    for i in range(1, args.rounds + 1):
        gen = directory / f"gen-{i:03}"
        gen.mkdir(exist_ok=True)
        state = gen / "metrics.json"
        model = gen / "model.npz"
        if state.exists():
            params = load(model)
            continue
        seed = args.seed + (i - 1) * (args.games + args.practice_games)
        print(f"generation={i} seed={seed}", flush=True)

        def sample(
            name, players, start, games, sims, level=None, explore=True, *, gen=gen
        ):
            path = gen / (name + ".bin")
            if args.resume and path.exists() and explore:
                rows = read(path)
                ends = rows[rows[:, 31] == 1, 30]
                if len(ends) != games:
                    raise ValueError(f"incomplete replay at {path}")
                hits = [int(np.sum(ends >= r)) for r in range(12, 16)]
                return {
                    "path": str(path),
                    "seed": start,
                    "games": games,
                    "practice": level,
                    "simulations": sims,
                    "positions": len(rows),
                    "reached": hits,
                    "wins": hits[-1],
                }
            if args.resume:
                path.with_suffix(".partial").unlink(missing_ok=True)
                if not explore:
                    path.unlink(missing_ok=True)
            return play(players, path, start, games, sims, args.batch, level, explore)

        normal = sample("self", params, seed, args.games, args.simulations)
        practice = sample(
            "practice",
            params,
            seed + args.games,
            args.practice_games,
            args.simulations,
            min(5, i),
        )
        history = [directory / f"gen-{j:03}" for j in range(max(1, i - 2), i + 1)]
        sources = [(args.expert, 0.40)]
        for folder in history:
            sources.extend(
                [
                    (folder / "self.bin", 0.46 / len(history)),
                    (folder / "practice.bin", 0.14 / len(history)),
                ]
            )
        candidate = fit(params, sources, args.steps, seed, 0.00022 / i**0.5)
        save(candidate, model)
        validation = sample(
            "validation",
            candidate,
            args.validation_seed,
            args.validation_games,
            args.validation_sims,
            None,
            False,
        )
        metrics = {
            "generation": i,
            "self_play": normal,
            "curriculum": practice,
            "validation": validation,
        }
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(metrics, indent=2))
        tmp.replace(state)
        params = candidate
        # Pick by normal-start wins first, then harder milestones. Never
        # select on curriculum scores. Keep learning from the latest weights.
        results = [
            json.loads(p.read_text())
            for p in sorted(directory.glob("gen-*/metrics.json"))
        ]
        best = max(results, key=lambda r: tuple(reversed(r["validation"]["reached"])))
        (directory / "best.txt").write_text(f"gen-{best['generation']:03}/model.npz\n")
        print(f"best generation={best['generation']}", flush=True)


def diagnose(args):
    """Measure model and prior on the same positions, excluding illegal actions."""
    params = load(args.model)
    rows = read(args.replay, params.score)
    ids = np.random.default_rng(0).choice(
        len(rows), min(65536, len(rows)), replace=False
    )
    rows = rows[ids]
    pred = []
    for i in range(0, len(rows), 2048):
        logits, values = forward(
            params.weights, mx.array(rows[i : i + 2048]), mx.array(params.normalize)
        )
        outputs = [logits, mx.sigmoid(values[:, :8])]
        if params.score:
            for start in (8, 8 + len(SUPPORT)):
                probs = mx.softmax(values[:, start : start + len(SUPPORT)], axis=1)
                outputs.append((probs * mx.array(SUPPORT)).sum(axis=1, keepdims=True))
        pred.append(np.asarray(mx.concatenate(outputs, axis=1)))
    predictions = np.concatenate(pred)
    prior = np.asarray(prior_logits(mx.array(rows), mx.array(params.normalize)))
    legal = prior > -1000
    logits = predictions[:, :4]
    residual = logits - prior

    def centered(score):
        mean = (score * legal).sum(axis=1, keepdims=True) / legal.sum(
            axis=1, keepdims=True
        )
        return float(np.std((score - mean)[legal]))

    def accuracy(score):
        return float(
            np.mean(
                np.where(legal, score, -np.inf).argmax(axis=1)
                == rows[:, 26:30].argmax(axis=1)
            )
        )

    def stats(a):
        return np.round(a.astype(float), 5).tolist()

    extra = {}
    if params.score:
        visits = rows[:, 26:30]
        # At evaluation ties in visit count go to the higher prior, then the last index.
        favorite = 3 - logits[:, ::-1].argmax(axis=1)
        extra = {
            "policy_outvoted": float(
                np.mean(visits[np.arange(len(visits)), favorite] < visits.max(axis=1))
            ),
            "mean_predicted_gain": float(predictions[:, 12].mean()),
            "mean_discounted_gain": float(rows[:, 33].mean()),
            "mean_predicted_final": float(predictions[:, 13].mean()),
            "mean_final": float(rows[:, 32].mean()),
        }
    else:
        extra = {
            "prior_std": centered(prior),
            "correction_std": centered(residual),
            "prior_agreement": accuracy(prior),
            "correction_agreement": accuracy(residual),
            "policy_agreement": accuracy(logits),
            "changed": float(np.mean(prior.argmax(axis=1) != logits.argmax(axis=1))),
        }
    print(
        json.dumps(
            {
                **extra,
                "rows": len(rows),
                "counter_min": stats(rows[:, 17:22].min(axis=0)),
                "counter_max": stats(rows[:, 17:22].max(axis=0)),
                "mean_predictions": stats(predictions[:, 4:11].mean(axis=0)),
                "observed": stats((rows[:, 30:31] >= np.arange(9, 16)).mean(axis=0)),
                "win_range": stats(np.percentile(predictions[:, 10], [0, 50, 99, 100])),
                "finite": bool(np.isfinite(predictions).all()),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    boot = commands.add_parser("bootstrap")
    boot.add_argument("expert", type=Path)
    boot.add_argument("output", type=Path)
    boot.add_argument("--seed", type=int, default=7)
    boot.add_argument("--stages", type=positive, default=3)
    boot.add_argument("--steps", type=positive, default=3000)
    boot.add_argument("--normalize-prior", action="store_true")
    boot.set_defaults(run=bootstrap)
    test = commands.add_parser("evaluate")
    test.add_argument("model", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--seed", type=int, default=8000000)
    test.add_argument("--games", type=positive, default=512)
    test.add_argument("--batch", type=positive, default=1024)
    test.add_argument("--simulations", type=int, default=8)
    test.add_argument(
        "--pipeline",
        action="store_true",
        help="Overlap independent search jobs and GPU inference",
    )
    test.add_argument("--practice", type=int, choices=range(6))
    test.set_defaults(
        run=lambda a: play(
            load(a.model),
            a.output,
            a.seed,
            a.games,
            a.simulations,
            a.batch,
            a.practice,
            pipeline=a.pipeline,
        )
    )
    learn = commands.add_parser("train")
    learn.add_argument("model", type=Path)
    learn.add_argument("expert", type=Path)
    learn.add_argument("output", type=Path)
    learn.add_argument("--rounds", type=positive, default=6)
    learn.add_argument("--steps", type=positive, default=2000)
    learn.add_argument("--games", type=positive, default=2048)
    learn.add_argument("--practice-games", type=positive, default=1024)
    learn.add_argument("--seed", type=int, default=200000)
    learn.add_argument("--validation-seed", type=int, default=500000)
    learn.add_argument("--validation-games", type=positive, default=512)
    learn.add_argument("--validation-sims", type=int, default=0)
    learn.add_argument("--batch", type=positive, default=2048)
    learn.add_argument("--simulations", type=positive, default=8)
    learn.add_argument("--resume", action="store_true")
    learn.set_defaults(run=train)
    audit = commands.add_parser("diagnose")
    audit.add_argument("model", type=Path)
    audit.add_argument("replay", type=Path)
    audit.set_defaults(run=diagnose)
    args = parser.parse_args()
    if getattr(args, "simulations", 0) < 0 or getattr(args, "validation_sims", 0) < 0:
        parser.error("simulation count must be non-negative")
    if args.run == train:
        end = args.seed + args.rounds * (args.games + args.practice_games)
        if (
            args.seed < args.validation_seed + args.validation_games
            and args.validation_seed < end
        ):
            parser.error("training and validation seeds overlap")
    print(f"device={mx.default_device()}", flush=True)
    args.run(args)


if __name__ == "__main__":
    main()
