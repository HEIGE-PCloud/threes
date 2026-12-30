# Why solving the last two cells exactly cannot get us to 99%

Consider the following relaxation of the [card-by-card model](prefix.md).
As usual, k = popcount(X) + |D| is the minimum number of cells after
combining everything possible on paper. A real board can be full even
at a much smaller k.

* Start at a permitted first boundary, with an arbitrary allowed maximum
  and bonus clock. Grant a win upon reaching X ≥ 4096.
* When k < 14 use the Swipe relaxation, choosing the maximum after seeing
  the hint and before resolving it. If the new k is 14, choose **any**
  consistent board before seeing the next hint.
* From there use the real board rules for every consecutive swipe with
  k ≥ 14. Keep all effects of previous swipes, including actual tile
  positions. Require the player to be alive on exit.

This game gives every real policy at least its real winning probability.
In particular, an actual trajectory can choose its actual layout on entry.
The first such k must equal 14 since one insertion increases k by at most
one. Earlier real losses do not hurt the comparison.

**A policy for this relaxation wins with probability at least
0.994302036700633.** Thus even retaining exact geometry for arbitrarily
many consecutive swipes in that region cannot by itself give a 99% upper
bound. This is a limitation on this proof method. It gives **no lower
bound** on what a player can do in the real game. The layout choices on
entry may be impossible to arrange through actual play.

## A policy with three layouts

Start with printed maximum 3072, feasible throughout the allowed even
entry range [1026,1544]. Outside the crowded region, choose the new
maximum in units of three to be H, the highest power of two ≤ X before
insertion. This respects both the one-doubling constraint and the cell
limit. The initial maximum equals H, and a single insertion adds at most
256 to X, which is already at least 1026. Thus the old maximum is always
H or H/2. When an insertion crosses 2048, the next X is at most 2303,
with at most 9 set bits, so k ≤ 13. Within a crowded visit the actual
maximum remains H until exit, since a swipe cannot make a tile above
the available mass.

For k = 14 there are 78 possible (X, d) cases in the range, with
d = |D| ≥ 2. Use the canonical tiles in one of the three permutations
in [barrier.rs](barrier.rs), with exactly two empty cells. The layout is
chosen before the hint. The same permutation works in 76 cases. The two
exceptions are (4093, 3) and (4091, 3). Exchanging 1 and 2 everywhere
preserves all pairs and swipes.

The verifier imports the project's [board](../../src/game/board.rs) and
[block](../../src/game/block.rs) code. For every ordinary hint it requires
at least one legal direction for which **every possible spawn position**
is safe. At each child it repeats that check on the actual resulting board
until k drops below 14 or X reaches 4096. It requires a live board on exit
even when the model grants a win. It allows arbitrary ordinary sequences
subject only to d ≤ 4 and charges every k = 16 outcome as a loss. This
covers every legal deck order. The recursion terminates because each
ordinary insertion increases either X or, at fixed X, d.

On a bonus at the first swipe of a visit, take any legal direction.
The verifier checks every eligible placement for every candidate that
exits the region, so the choice never needs to anticipate a hidden card.
Charge all other bonus outcomes on entry as losses. Charge **every** bonus
on a later swipe of the same visit as a loss too. These pessimistic charges
are valid even when a real player might survive.

## Probability calculation

The policy fixes all choices needed for the probability calculation.
In addition to the deck and clock from the prefix recursion, keep the
current maximum and whether the visit was already in progress. The layout
certificates guarantee ordinary survival for every uncharged continuation,
so the probability of the charged events does not require tracking a board.
At each step average the ordinary outcomes by their remaining counts and
the bonus outcomes by window and candidate. Round **up** at every division
to upper-bound loss of this particular policy. This reverses the rounding
direction used to bound optimal play from above.

Across all 260 even entry values and 41 clock states with this starting
maximum, the largest computed loss bound is 5697963299367 / 10^15.
The proof only needs one permissible starting state, since the relaxation
lets the player choose the best one.

Run from this directory with a recent Rust compiler.

```sh
rustc --edition=2024 -O -C overflow-checks=yes barrier.rs -o ../../target/barrier
../../target/barrier
```
