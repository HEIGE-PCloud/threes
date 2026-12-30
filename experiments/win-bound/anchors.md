# Preserving the 3072 and 6144 positions from the normal deal

**Result about a relaxation.** Even with all the restrictions below, a
policy wins with probability at least **0.994302039852563**. Consequently
an upper bound below 99% requires something more. This gives no achievable
win rate in the real game.

* Use the [normal deal, shuffles and hints](README.md). Every turn uses a
  legal swipe, including the turn entering the crowded region. All possible
  spawn positions matter.
* At **every** turn preserve the identities and cells of all printed 3072
  and 6144 tiles. They may only appear, move or merge through actual swipes.
* If k = popcount(X) + |D| ≤ 13, allow the smaller tiles to be replaced
  before drawing the hint, preserving X and D. The hint uses the largest
  tile on the resulting board. If k ≥ 14 preserve the entire layout. A
  loss after insertion counts before any rearrangement.
* Require an actual 12288 tile to win.

Any real strategy can simply leave all tiles untouched at the replacement
step. The extra freedom includes splitting and combining small tiles on
paper. This experiment isolates what remembering the largest two ranks and
requiring a legal entry into k = 14 can accomplish. The [earlier experiment](barrier.md)
allowed an arbitrary new layout upon entering k = 14.

## Getting to the starting region

Let d = |D|. Before X reaches 1024 there can be no 3072. With k ≤ 13 use
the canonical multiset and any legal swipe. The board after insertion has
at most 14 occupied cells. Below 1024 the only possible k ≥ 14 is X = 1023,
d = 4. From there a swipe exists and every possible insertion increases X
since another majority small is impossible. At most 15 cells are occupied
after that swipe. The resulting X is at most 1087 since the largest
possible bonus was 64 units.

At the first X ≥ 1024 use two 1536s in the first two cells of the top row
and the canonical remainder. Swipe left. This makes the first 3072 in the
corner. The board is live for all possible incoming cards. Use
left swipes with this tile fixed until the next ordinary deck boundary.
There is always at least one smaller tile after insertion. It can be placed
beside a vacancy in a lower row. The smaller tiles together are worth less
than 1024 units so they cannot produce a second 3072 during this interval.

Indeed the first swipe making 3072 adds at most 64 units. Up to the next
boundary there are at most 12 ordinary draws contributing at most 12
units and two bonuses of at most 128 units each. Thus X stays at most 1419,
with at most nine set bits, so k ≤ 13. The first boundary after making 3072
has even X ≥ 1026. To see strict inequality over 1024, a complete deck
ends with d = 0, and the last ordinary card always increments X.
The bonus cycle is active. We take the worst case over the same 260
even values and 41 possible clocks as in the earlier calculation.

## The position rule

[anchors.rs](anchors.rs) checks the following policy. These are the only
occupied cells of the tracked ranks, listed from the top left toward the
right. Other cells may contain smaller tiles.

| Current prefix | X range checked | Next prefix after the swipe |
|---|---|---|
| 3072 | 1026–2175 | Add a second 3072 if X ≥ 2048 |
| 3072, 3072 | 2048–2303 | Merge into 6144 |
| 6144 | 2048–3327 | Add a 3072 if X ≥ 3072 |
| 6144, 3072 | 3072–4095 | Keep both |

Creating each new 3072 requires putting two 1536s next to each other
in the smaller part of the board and merging them. The second 3072 and
its subsequent merge into 6144 take **two different swipes**. In
particular there are still five bonus windows on the intervening turn.
Every admissible increment is checked against the ranges in the table.

The low-tile layouts use d copies of the majority small and the descending
binary expansion of the remaining units, with the two 1536s separated out
when required. Interchanging 1 and 2 is a symmetry. At k ≤ 12 we verify
a legal direction that leaves at least two vacant cells before insertion,
with the prescribed next prefix. The case of no smaller tiles at all is
excluded because each completed turn inserts one. A single card raises
k by at most one, so only k = 13 can enter the crowded region.

## The earlier entry test

At k = 13 there are 298 cases of (X,d,prefix) in the checked ranges.
Six explicit permutations cover them. Each layout is selected **before**
seeing the ordinary hint or bonus triple. For each possible hint there
must then be one direction that works for every eligible position and
every candidate in that hint. The first layout already covers 268 cases.

At k ≥ 14, use the resulting board exactly, including the new card and all
earlier tile positions. Check the full tree of ordinary continuations
until k drops below 14 or X crosses the threshold. Each ordinary
hint must have a safe direction for all spawn positions. This allows
every ordinary order consistent with d ≤ 4. Charge every k = 16 outcome
as a loss. On the first turn at k = 14, require a direction keeping the
tracked positions unchanged for every bonus leading back below 14.
Charge all other bonuses during the visit as losses. The recursion is
finite because every ordinary insertion increases X or increases d
at fixed X. The verifier imports the project's actual
[board](../../src/game/board.rs) and [block](../../src/game/block.rs)
implementations and tests for terminal losses even on exit.

## Completing the real merge

At the first crossing of X = 4096, the old X was at least 3840.
The tracked prefix is 6144, 3072. The new X is at most 4351, so
k ≤ 1 + 8 + 4 = 13. One last reconfiguration of smaller tiles is allowed.
Put two 1536s in the rest of that row. The binary remainder and excess
smalls take at most twelve other cells. Swipe left three times with no
further help.

    6144  3072  1536  1536
    6144  3072  3072     *
    6144  6144     *     *
    12288    *     *     *

Each required merge is the first available pair in the row. The stars
cannot interfere. The verifier checks all 1280 combinations of crossing
mass and imbalance against all eligible positions and all eleven possible
incoming values on all three swipes, including sequences that the decks
would never generate.

## Probability and reproduction

The [prefix recurrence](prefix.md) now carries the four positional states
and a bit for whether the visit was already in progress. The witnesses
guarantee survival outside charged outcomes, so averaging the charges
requires no assumptions about which legal spawn position is picked.
The program averages by remaining card counts, the actual bonus cycle
and the overlapping triples. It rounds **up** at every division. The
largest loss bound over the entry states is 5697960147437 / 10^15.

```sh
mkdir -p ../../target
rustc --edition=2024 -O -C overflow-checks=yes anchors.rs -o ../../target/anchors
../../target/anchors
```
