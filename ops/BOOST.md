# Learning corrections to Swipe-Line V8

Freeze the [Gen 12 teacher](DISTILL.md), including the policy logits. Add one
shared scalar correction per legal direction, then take a softmax over moves.
Train against the original 256-simulation PUCT visit fractions. Search, score
and future game outcomes are never input features. The value head stays frozen.

| Arm | Correction | Input per action |
| --- | --- | --- |
| base | zero | replay the original zero-search policy |
| mlp | one 128-unit GELU hidden layer | 160 frozen features before the policy and value heads |
| hidden | LightGBM | the same 160 features |
| raw | LightGBM | 16 tile ranks in swipe order, hint and five counter features |
| both | LightGBM | all 182 features |

Raw views read each line in the direction of the swipe, destination first.
Choose the lexicographically smaller of the two equivalent orders of the
parallel lines. The four directions share a predictor, preserving rotations
and reflections. All arms keep V8 as the starting prediction, including raw.

Draw 262,144 training boards per teacher panel over four rounds. Hold out the
first 128 deals of each round to sample 8,192 development boards per panel.
All arms see the same 1,048,576 training boards and 32,768 development boards.
Select the MLP by development cross-entropy every 250 steps up to 3,000 Adam
steps of 2,048 boards. Train up to 256 trees of at most 31 leaves and depth
six with 32 rounds of patience. The tree objective groups four moves per
position. It recomputes softmax gradients at the current corrected logits.
Compare the exported JAX trees with native LightGBM on all development boards.

Report move agreement on 131,072 separate held-out teacher positions.
The primary measure is paired zero-search mean score on 8,192 deals starting
at 851,600,000. These are the same deals used for the final distillation test.
Also report 2,048 validation games starting at 812,800,000. Baseline outcomes
must match the earlier study game by game. Intervals estimate variation across
deals for a single training seed, with no multiple-comparison adjustment.

## Run on the 5090

From /workspace/swipe-boost-g12 with the scripts and ops directories copied
from a commit recorded in study.revision, install the optional package locally.

```sh
uv pip install --no-cache --no-deps --only-binary=:all: --python ../threes-lab/.venv/bin/python --target ./vendor lightgbm==4.6.0
PYTHONPATH="$PWD/vendor" JAX_PLATFORMS=cpu ../threes-lab/.venv/bin/python -B -m unittest scripts.jax_zero.test_line_boost
cp ops/boost-g12.conf /etc/supervisor/conf.d/threes-boost-g12.conf
supervisorctl reread
supervisorctl update threes-boost-g12
supervisorctl start threes-boost-g12
```

The wrapper waits for the distillation worker to exit successfully before
loading JAX. CPU fits the trees. The GPU handles feature extraction, MLP
training and complete games. Progress and results are in results/live.json
and results/report.json. Place a STOP file under results to pause between
arms. Restart with the same revision and data after moving the file aside.
