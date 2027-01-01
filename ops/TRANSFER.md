# Which search teacher transfers to greedy play?

This is an offline screen for V9 using frozen Swipe-Line V8 Gen 12. The
primary endpoint is **mean score without external search after 6,000
policy updates**. Keep the 3,000-update checkpoint as a secondary endpoint
because held-out imitation error in the [capacity study](CAPACITY.md)
started rising between those two measurements. The original trainer stays
paused. All student checkpoints have an inactive value output.

## Three teachers

Use the [four teacher panels](DISTILL.md) containing 4,194,304 distinct
deal and turn pairs from 8,192 conventional PUCT games. The 131,072
held-out positions come from a disjoint 2,048 games. Each method uses the
same public observation, card history, turn number and simulation keys.
The search paths can diverge immediately. No training exploration is added.

| Method | Root selection at 256 simulations | Policy supervision |
| --- | --- | --- |
| baseline | Conventional PUCT | Archived visit fractions |
| scaled | PUCT with scaled root action values | New visit fractions |
| halving | Scaled values and two rounds of elimination | Softmax of the two finalists' scores |

The halving allocation spends half the simulations on all legal moves and
half on the finalists. Its visit counts need not distinguish the winner.
The original search logic overrides all targets for an immediate win. The
label worker checks the checkpoint and each source digest, reconstructs
observations, verifies 2,048 original PUCT distributions per panel exactly,
and checks probability mass and legal moves on every new label.

The panel favors positions visited by the original teacher. This isolates
differences in targets at a fixed distribution of inputs. It leaves open
how the training data would change if each teacher generated games.

## Four students

Every fit starts from the same original policy with a fresh Adam optimizer.
New output projections start at zero. The trainer checks greedy moves and
probabilities before the first update. Gradients reach the original trunk
and new layers. Each variant preserves the eight square symmetries.

| Student | Parameters | Computation |
| --- | ---: | --- |
| base | 1,004,994 | The six-pass policy from the previous study |
| recurrent | 1,014,450 | Three rounds of gated cell refinement, reusing the last two blocks each round |
| action | 1,023,907 | Four oriented, action-conditioned boards with two shared board passes each |
| latent | 1,024,853 | Three levels of learned four-way expansion with a differentiable backup |

The recurrent cell repeatedly receives the original board encoding. The
action student uses a learned transform for each ordered lane and the
distance to the destination edge. All candidate boards share weights and
are scored with the same readout. The latent student forms 4, 16 and 64
hidden states. A shared transition sees the parent, a direction token and
the relation between successive actions. Learned edge scores and leaf
values propagate to the root by soft action selection. Only root legality
is known. There is no simulator inside this network and no direct supervision
for its internal rewards, transitions or chance outcomes. The representations
may support scoring without corresponding to literal future game states.

These are warm-started extensions with a common representation and an
equal update budget. Compute per move varies. The held-out diagnostics
also disable the extra computation after fitting and count changed choices.
That measures reliance on the addition. The separately trained base is
the control for whether the addition helped.

## Fitting and evaluation

Cross all three teachers with all four students and three training seeds
(139822, 707311, 412659). Within a seed use identical sample indices and
symmetries across all twelve combinations. Draw 2,048 positions per
update with replacement. Use BF16 dense kernels, policy cross-entropy,
the V8 online schedule starting at 0.000064, gradient clipping at 1
and EMA 0.999 with the same initial averaging rule as the capacity study.

Each EMA and the untouched checkpoint play 8,192 new deals beginning at
926,500,000. Preserve game IDs and real draw streams. Measure early exits
before 200 moves, 6,144 reach, and 12,288 wins alongside mean score.
KL to each teacher is diagnostic. Comparing raw loss between teachers
mixes prediction error with the entropy of their targets.

For each architecture compare teachers with the student held fixed.
For each teacher compare architectures with the teacher held fixed.
Summaries require all three seeds. Average the three differences on each
deal before estimating an approximate 95% interval over deals. The report
also shows each seed's score difference separately. Intervals are conditional
on the three fitted models and have no multiple comparison adjustment.
Confirm any apparent winner on independent deals before a long run.

## Reproduction

Use sibling directories under /workspace on the experiment machine with
the V8, distillation and threes-lab directories in place. Each experiment
gets the tracked scripts/jax_zero directory and its own full Git hash
in study.revision. The labels use commit 0a54fa7. The student worker uses
94f7b5e. Copy the relevant ops files from each revision. Both workers
require the V8 stop marker, a stopped trainer and at least 1 GiB free.

| Directory | Supervisor job | Ops files |
| --- | --- | --- |
| swipe-teachers-g12 | threes-teachers-g12 | teachers-g12.conf |
| swipe-transfer-g12 | threes-transfer-g12 | transfer-g12.conf and transfer-g12.sh |

Install each configuration in /etc/supervisor/conf.d, run supervisorctl
reread and update only these groups. Start the label service first. The
transfer service waits for it to exit and validates the completed manifest.
Use results/STOP in the respective directory to interrupt at a safe boundary.
Restart the same revision to reuse completed label panels and student fits.

Read results/live.json in each directory for progress. The labels have
checksums in results/labels.json. The transfer directory contains
results/report.json, per-deal arrays and EMA checkpoints. Only completed
game panels appear in the report. The summary is keyed by update count.

After completion, run
`python experiments/swipe-v8-g12-transfer/check.py results` from the
student workspace with the final verification script. It checks all 73
game files, all 72 fitted checkpoints and the saved paired statistics.
It also gives Bonferroni-adjusted intervals for 11 comparisons at each
checkpoint separately. Two compare alternative teachers with conventional
PUCT for the base student, and nine compare new architectures with the
base student for their respective teachers. The primary family is at
6,000 updates. The 3,000-update family is exploratory.
