# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2.0"]
# ///
"""Residual policy and outcome prediction for the Rust stochastic search."""
import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np


def initialize(seed, width=384, blocks=3):
    rng = np.random.default_rng(seed)
    sizes = [16 * 16 + 16 + 5] + [width] * (1 + 2 * blocks) + [12]
    params = []
    for i, (n, m) in enumerate(zip(sizes, sizes[1:])):
        scale = (2 / n)**0.5 if m != 12 else 0.005
        params.extend([mx.array(rng.normal(size=(n, m)).astype("f") * scale),
                       mx.zeros((m,))])
    return params


def forward(params, x, dtype=mx.float32):
    # Raw tile and hint categories, with 5 public counter features.
    ids = x[:, :17].astype(mx.int32)
    encoded = (ids[:, :, None] == mx.arange(16)).reshape(x.shape[0], -1)
    h = mx.concatenate([encoded, x[:, 17:22]], axis=1).astype(dtype)

    def layer(i, h):
        return h @ params[i].astype(dtype) + params[i+1].astype(dtype)

    def norm(h):
        return mx.fast.layer_norm(h, None, None, 1e-5)

    h = layer(0, h)
    for i in range(2, len(params)-2, 4):
        residual = mx.maximum(layer(i, norm(h)), 0)
        h = h + layer(i+2, residual)
    y = layer(-2, norm(h)).astype(mx.float32)
    # Prior and legal mask are outside the neural network.
    prior = x[:, 22:26]
    logits = mx.where(prior > -1000, prior + y[:, :4], -1e6)
    return logits, y[:, 4:]


def loss(params, rows):
    logits, y = forward(params, rows)
    pi = rows[:, 26:30]
    ce = mx.logsumexp(logits, axis=1) - (logits * pi).sum(axis=1)
    # Undiscounted terminal outcomes for 192 through 12288. A short-term
    # survival target adds resolution when two positions have similar chances.
    reached = rows[:, 30:31] >= mx.arange(9, 16)
    survive = (rows[:, 31:32] > 50) | (rows[:, 30:31] == 15)
    targets = mx.concatenate([reached, survive], axis=1).astype(mx.float32)
    bce = mx.logaddexp(y, 0.) - targets * y
    return (ce + bce[:, :6].mean(axis=1) + bce[:, 6] + 0.5*bce[:, 7]).mean()


@mx.compile
def update(params, first, second, rows, scale):
    cost, grad = mx.value_and_grad(loss)(params, rows)
    norm = mx.sqrt(sum((g*g).sum() for g in grad))
    grad = [g / mx.maximum(1., norm) for g in grad]
    first = [0.9*m + 0.1*g for m, g in zip(first, grad)]
    second = [0.999*v + 0.001*g*g for v, g in zip(second, grad)]
    params = [w - scale*m/(mx.sqrt(v)+1e-8) for w,m,v in zip(params,first,second)]
    return params, first, second, cost


def symmetries():
    # Each entry maps destination indices back to source indices.
    grid = np.arange(16).reshape(4,4)
    dirs = np.array([0,1,2,3])
    out = []
    for _ in range(4):
        for cells, actions in [(grid,dirs),(grid[:, ::-1],dirs[[0,1,3,2]])]:
            order = np.arange(32)
            order[:16] = cells.ravel()
            order[22:26] = 22 + actions
            order[26:30] = 26 + actions
            out.append(order)
        grid = np.rot90(grid)
        dirs = dirs[[3,2,0,1]]
    return np.stack(out)


def read(path):
    rows = np.memmap(path, dtype="<f4", mode="r").reshape(-1, 32)
    if rows[-1, 31] != 1:
        raise ValueError(f"incomplete episode in {path}")
    return rows


def save(params, path):
    weights = {str(i): np.asarray(w) for i,w in enumerate(params)}
    if not all(np.isfinite(w).all() for w in weights.values()):
        raise ValueError("nonfinite model")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **weights)
    tmp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return [mx.array(f[str(i)]) for i in range(len(f.files))]


def fit(params, sources, steps, seed, lr, batch=2048):
    # Sample a fixed mixture from disk-backed trajectories. Sample uniform
    # positions inside each source. Reset Adam at generation boundaries.
    rng = np.random.default_rng(seed)
    first = [mx.zeros_like(p) for p in params]
    second = [mx.zeros_like(p) for p in params]
    replay = [(read(path), fraction) for path,fraction in sources]
    counts = [int(batch*f) for _,f in replay]
    counts[0] += batch - sum(counts)
    assert min(counts) > 0
    permutations = symmetries()
    start = time.monotonic()
    for step in range(1, steps+1):
        data = np.concatenate([pool[rng.integers(len(pool),size=n)]
                               for (pool,_), n in zip(replay,counts)])
        # Retain the original orientation in half the batches.
        if rng.integers(2):
            data = data[:, permutations[rng.integers(8)]]
        scale = lr * (1-.999**step)**.5/(1-.9**step) * (1-.8*step/steps)
        params,first,second,cost = update(params,first,second,mx.array(data),mx.array(scale,mx.float32))
        mx.eval(params,first,second,cost)
        if not np.isfinite(cost.item()):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        if step in (1,steps) or step % 500 == 0:
            print(f"step={step}/{steps} samples={step*batch} loss={cost.item():.5f} "
                  f"elapsed={time.monotonic()-start:.1f}s",flush=True)
    return params


def bootstrap(args):
    args.output.mkdir()
    params = initialize(args.seed)
    print(f"device={mx.default_device()} parameters={sum(p.size for p in params)}",flush=True)
    for stage in range(args.stages):
        params = fit(params, [(args.expert,1.)],args.steps,args.seed+stage,
                     .0007/(stage+1))
        save(params,args.output / f"bootstrap-{stage+1:02}.npz")



@mx.compile
def predict(params, x):
    logits, outcomes = forward(params, x, mx.float16)
    p = mx.sigmoid(outcomes)
    # Keep the final merge as the dominant objective. The other outcomes
    # distinguish states while wins from a normal deal are still rare.
    v = .55*p[:, 6] + .25*p[:, :6].mean(axis=1) + .20*p[:, 7]
    return mx.concatenate([mx.softmax(logits, axis=1), v[:, None]], axis=1)


def play(params, path, seed, games, simulations, batch, practice=None, explore=False):
    import subprocess
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    cmd = ["target/release/zero_search", tmp, "--games", str(games),
           "--seed", str(seed), "--simulations", str(simulations), "--batch", str(batch)]
    if practice is not None:
        cmd.extend(["--practice", str(practice)])
    if explore:
        cmd.append("--explore")
    start = time.monotonic()
    calls = leaves = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as rust:
        while True:
            header = rust.stdout.read(4)
            if len(header) != 4:
                raise RuntimeError("search exited before the final packet")
            n = int.from_bytes(header, "little")
            if n == 0:
                break
            if n > batch:
                raise RuntimeError("oversize leaf batch")
            inputs = np.frombuffer(rust.stdout.read(n * 26 * 4), "<f4").reshape(n, 26)
            # Limit graph specializations as games finish at different times.
            padded = np.zeros((1 << max(5, (n-1).bit_length()), 26), dtype="f")
            padded[:n] = inputs
            y = predict(params, mx.array(padded))
            rust.stdin.write(np.asarray(y)[:n].tobytes())
            rust.stdin.flush()
            calls += 1
            leaves += n
        if rust.wait():
            raise RuntimeError("search failed")
    tmp.replace(path)
    rows = read(path)
    ends = rows[rows[:, 31] == 1, 30]
    if len(ends) != games:
        raise RuntimeError("episode count mismatch")
    hits = [int(np.sum(ends >= rank)) for rank in range(12, 16)]
    result = dict(path=str(path), seed=seed, games=games, practice=practice,
                  simulations=simulations, positions=len(rows), reached=hits,
                  wins=hits[-1], calls=calls, leaves=leaves, seconds=round(time.monotonic()-start, 2))
    print(json.dumps(result), flush=True)
    return result


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive number")
    return n


def train(args):
    # One committed state per generation. Current and previous two
    # generations stay in the training distribution along with the expert.
    directory = args.output
    settings = {k:str(v) for k,v in vars(args).items()
                if k not in ("run", "output", "rounds", "resume")}
    manifest = directory / "settings.json"
    if args.resume:
        if json.loads(manifest.read_text()) != settings:
            raise ValueError("resume requires the same input files, seeds and search settings")
    else:
        directory.mkdir()
        manifest.write_text(json.dumps(settings, indent=2))
    params = load(args.model)
    for i in range(1, args.rounds+1):
        gen = directory / f"gen-{i:03}"
        gen.mkdir(exist_ok=True)
        state = gen / "metrics.json"
        model = gen / "model.npz"
        if state.exists():
            params = load(model)
            continue
        seed = args.seed + (i-1)*(args.games + args.practice_games)
        print(f"generation={i} seed={seed}", flush=True)
        def sample(name, players, start, games, sims, level=None, explore=True):
            path = gen / (name + ".bin")
            if args.resume and path.exists() and explore:
                rows = read(path)
                ends = rows[rows[:,31]==1,30]
                if len(ends)!=games:
                    raise ValueError(f"incomplete replay at {path}")
                hits = [int(np.sum(ends>=r)) for r in range(12,16)]
                return dict(path=str(path), seed=start, games=games, practice=level,
                            simulations=sims, positions=len(rows), reached=hits, wins=hits[-1])
            if args.resume:
                path.with_suffix(".partial").unlink(missing_ok=True)
                if not explore:
                    path.unlink(missing_ok=True)
            return play(players,path,start,games,sims,args.batch,level,explore)

        normal = sample("self",params,seed,args.games,args.simulations)
        practice = sample("practice",params,seed+args.games,args.practice_games,
                          args.simulations,min(5, i))
        history = [directory / f"gen-{j:03}" for j in range(max(1,i-2),i+1)]
        sources = [(args.expert, .40)]
        for folder in history:
            sources.extend([(folder/"self.bin",.46/len(history)),
                            (folder/"practice.bin",.14/len(history))])
        candidate = fit(params,sources,args.steps,seed,.00022 / i**.5)
        save(candidate,model)
        validation = sample("validation",candidate,args.validation_seed,
                            args.validation_games,args.validation_sims,None,False)
        metrics = dict(generation=i, self_play=normal, curriculum=practice, validation=validation)
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(metrics,indent=2))
        tmp.replace(state)
        params = candidate
        # Pick by normal-start wins first, then harder milestones. Never
        # select on curriculum scores. Keep learning from the latest weights.
        results = [json.loads(p.read_text()) for p in sorted(directory.glob("gen-*/metrics.json"))]
        best = max(results,key=lambda r: tuple(reversed(r["validation"]["reached"])))
        (directory/"best.txt").write_text(f'gen-{best["generation"]:03}/model.npz\n')
        print(f'best generation={best["generation"]}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    boot = commands.add_parser("bootstrap")
    boot.add_argument("expert", type=Path)
    boot.add_argument("output", type=Path)
    boot.add_argument("--seed", type=int, default=7)
    boot.add_argument("--stages", type=positive, default=3)
    boot.add_argument("--steps", type=positive, default=3000)
    boot.set_defaults(run=bootstrap)
    test = commands.add_parser("evaluate")
    test.add_argument("model", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--seed", type=int, default=8000000)
    test.add_argument("--games", type=positive, default=512)
    test.add_argument("--batch", type=positive, default=1024)
    test.add_argument("--simulations", type=int, default=8)
    test.add_argument("--practice", type=int, choices=range(6))
    test.set_defaults(run=lambda a: play(load(a.model), a.output, a.seed, a.games,
                                         a.simulations, a.batch, a.practice))
    learn = commands.add_parser("train")
    learn.add_argument("model", type=Path)
    learn.add_argument("expert", type=Path)
    learn.add_argument("output", type=Path)
    learn.add_argument("--rounds", type=positive, default=6)
    learn.add_argument("--steps", type=positive, default=2000)
    learn.add_argument("--games", type=positive, default=2048)
    learn.add_argument("--practice-games", type=positive, default=1024)
    learn.add_argument("--seed", type=int, default=200000)
    learn.add_argument("--validation-seed",type=int,default=500000)
    learn.add_argument("--validation-games",type=positive,default=512)
    learn.add_argument("--validation-sims",type=int,default=0)
    learn.add_argument("--batch",type=positive,default=2048)
    learn.add_argument("--simulations",type=positive,default=8)
    learn.add_argument("--resume",action="store_true")
    learn.set_defaults(run=train)
    args = parser.parse_args()
    if args.run == train:
        end = args.seed + args.rounds * (args.games+args.practice_games)
        if args.seed < args.validation_seed + args.validation_games and args.validation_seed < end:
            parser.error("training and validation seeds overlap")
    print(f"device={mx.default_device()}", flush=True)
    args.run(args)


if __name__ == "__main__":
    main()
