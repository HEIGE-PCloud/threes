# Gen 128 early losses

In the [512-deal comparison](../README.md#matched-512-game-comparison), 76 games with 256 simulations ended before move 500. We replayed all 76 on the 4090, matching length, score and highest tile. All 27,034 moves were uniquely identifiable from the root visits, public state and recorded transition. Three ties required the observed transition to identify the original move. Future draws never enter the Rust evaluation.

## Inspect the positions

From this directory, run `python3 verify.py` and `python3 view.py`. Open `early-loss-review.html` locally. Both scripts use the standard library. The tables are [games](games.csv), [positions](cases.csv) and [legal actions](actions.csv). Moves are one-based. U, D, L and R mean up, down, left and right.

## What the search found

After each legal first swipe, the [Rust probe](../../examples/loss_risk.rs) enumerates eligible entry lanes, hidden tile candidates and future public hints. It minimizes the probability of dying within four swipes, choosing future moves only after the relevant hints are visible. We call a move risky if it adds at least 10 percentage points of loss probability compared with the safest move. This diagnostic can penalize legitimate score gambles. It does not estimate the chance of winning.

| Move selection on the 27,034 original boards | Risky moves | Games affected |
|---|---:|---:|
| Policy alone | 151 | 59 |
| Original 256 visits | 42 | 35 |
| Rebatched 256 visits | 40 | 31 |
| Rebatched 256 with exact values one move before certain loss | 37 | 32 |
| 512 visits | 31 | 26 |
| 1,024 visits | 21 | 20 |
| Rust-fast cap 8 and cutoff 0.003 | 5 | 5 |

No original move incurred avoidable one-swipe risk. On 73 final boards every move and spawn lost. The 256-simulation probe matched every rebatched visit vector. The mean simulation reached 2.32 swipes and the median maximum was four. At 22,331 positions no simulation reached a terminal state. At every one of the 42 risky positions some simulations reached a terminal state, with median 35.5 terminal simulations across all actions.

The fresh 256 run used padded batches of 1,024. It agreed with the original on 26,761 of 27,034 choices. Use this control for the Q comparison because original returns were not logged. Q is the mean backed-up discounted point gain for a swipe. PUCT compresses Q and adds a prior-dependent exploration bonus during selection. Visits count the entire exploration history. On 24 of the 40 rebatched risky choices, the largest Q belonged to a safer action. Selecting the highest Q across all boards yielded 25 risky choices. A sparsely visited action can have an unreliable Q.

For seed 30,000,309, move 156, left received 144 visits and Q 11,685 in the replay. Right received 111 and Q 14,340. The other visit went down. Left carried 33.3% four-swipe risk and right 0%. Both 512 and 1,024 simulations picked right. The original search had 143 left and 112 right. Across the 42 risky moves, mean policy mass on the chosen move was 61.8% before search and 65.2% in the original visit distribution. It decreased in 20 cases. Validation used no exploration noise. Actual self-play adds root noise, so these distributions illustrate the training mechanism without measuring the exact targets used by the learner.

## Fresh continuations

The 112 positions include each game's largest predicted survival advantage for Rust among disagreements, the first disagreement with a predicted advantage of at least 15 points or a four-swipe risk reduction of at least 10 points, and all 42 risky decisions. Screening averaged 48 sampled next states per legal move. We tested 376 legal actions on 48 new random streams each, paired across actions. After the first swipe, every branch used Gen 128 with 256 simulations for up to 49 more moves. Different actions can map the same random draws to different spawns.

At the first risky move in each of 35 affected games, the 1,680 trials per choice gave the following results. Each row changes one move only.

| First move | Alive after 50 swipes | Mean discounted points over 50 swipes |
|---|---:|---:|
| Original | 60.8% | 3,115 |
| Rebatched 256 by visits | 62.3% | 3,146 |
| Rebatched 256 by Q | 70.0% | 3,498 |
| 512 by visits | 69.0% | 3,537 |
| 1,024 by visits | 71.9% | 3,663 |
| Rust-fast | 73.0% | 3,636 |

The subset deliberately selects failures of the original method. Other choices can benefit from regression to the mean. A fresh full-game comparison is needed before changing search or its training targets. Across 112 positions, four individual Rust advantages and no reverse differences passed a two-sided exact paired sign test on discordant survival outcomes at 0.05/112. For seed 30,000,309, move 156, left survived 28/48 and right 46/48. The hindsight analysis in games.csv separately uses the original random streams. It only counts swaps when the control reproduced the original time of death (3,547/3,800 controls). Rebatching can change later decisions.

## Why survival calibration can mislead

The auxiliary label is more than 50 moves left or eventual victory. Its binary cross-entropy has coefficient 0.25/8. Search uses the discounted score-gain distribution and the policy. The auxiliary output affects shared features during training but never directly enters search.

On [8,192 later games](control.csv) from continuous replay generations 137–140, 7,690 forced final losses were 0.091% of 8,438,846 positions. Only 1,096 were from games shorter than 500 moves. The [checkpoint comparison](trend-137.csv) uses the same 65,536 sampled positions and all final boards. Gen 65 to 128 survival log loss changed from 0.15237 to 0.15158. Gen 128 median predicted survival on forced early losses was 66.3% despite zero true survival. Across all forced losses median predicted future points were 8,691 and median realized gain was 3.

A [paired replay experiment](sampling-search.csv) started from Gen 128 and sampled 524,288 rows with replacement from generations 137–138. Both arms used 1,024 updates of batch 1,024 with the existing loss and initial learning rate 0.0001. For the second arm we replaced every sixteenth row with a random position from the last four moves. We evaluated on the same 65,536 sampled positions from generations 139–140 and 549 forced early losses from that split. The two seeds are training replicates on the same data.

| Arm | Median survival on forced early losses | Overall survival log loss | Risky moves at 256 |
|---|---:|---:|---:|
| Frozen | 64.1% | 0.14738 | 40 |
| Uniform | 64.3%, 65.0% | 0.14746, 0.14742 | 36, 38 |
| Extra last four | 9.6%, 9.6% | 0.15663, 0.15655 | 46, 46 |

Oversampling endings shifts the outcome distribution for all heads. It fixed 15 and 16 risky choices relative to frozen weights and introduced 21 and 22 new ones. The experiment does not isolate the auxiliary loss. No adapted weights were deployed.

## Reproduction with original run artifacts

The heavy probes require the original CNN run and retained self-play files, which are outside this repository and may be pruned by the trainer. The published tables can be inspected without them. The experiment used JAX 0.6.2, the `codex/jax-search` implementation and an RTX 4090. Gen 128 model SHA-256 was `c9d34db501fbdf0e4870cd7818b1ce1a0a5b7afe47c3f1366cbec29f701b2c92`. Run from the Rust worktree root in the JAX environment. Set JAX_ROOT and CNN_RUN to absolute paths. Use a clean scratch directory for each run.

```sh
set -eu
ROOT=$PWD
AUDIT=$ROOT/experiments/early_losses
cargo test --locked --release --example loss_risk
cargo build --locked --release --example loss_risk
export PYTHONPATH="$JAX_ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$(mktemp -d)"
ln -s "$CNN_RUN" cnn-134k
ln -s cnn-134k/gen-0128/model.npz model.npz
python -m scripts.jax_zero.search_trial cnn-134k trial --generations 128 --simulations 256 --games 512 --seed 30000000 --chunk 8 --require-gpu
python "$AUDIT/replay.py"
RAYON_NUM_THREADS=16 "$ROOT/target/release/examples/loss_risk" 76 <public.bin >risk.csv
for script in roots correction coverage_probe branches extra sampling
do
    python "$AUDIT/$script.py"
done
for script in control trend report ranking
do
    JAX_PLATFORMS=cpu python "$AUDIT/$script.py"
done
python "$AUDIT/verify.py"
python "$AUDIT/view.py"
```
