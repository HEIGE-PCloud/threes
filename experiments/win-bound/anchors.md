# Preserving every 1536, 3072 and 6144 from the normal deal

**A policy for the relaxation below wins at least 0.994308034380213 of
games in probability.** This proves a limitation on the method. It gives
no lower bound on the real game's win probability. In particular, even
enforcing all of the following constraints cannot prove a ceiling below
99% while allowing the remaining freedom over small tiles.

* Use the [normal deal, shuffles and hints](README.md). Every turn uses
  a legal swipe, including the turn entering the crowded region. Every
  eligible spawn position matters. A win requires an actual 12288.
* At **every** turn preserve the identities and cells of all printed
  1536, 3072 and 6144 tiles. They can only appear, move or merge through
  actual swipes. These are all the ranks below the goal too large to
  enter as a bonus, since the largest offered value is 6144 / 8 = 768.
* If k = popcount(X) + |D| ≤ 13, allow the tiles worth at most 768 to
  be replaced before drawing the hint, preserving X and D. The hint uses
  the largest tile on the resulting board. If k ≥ 14 preserve the entire
  layout. A loss after insertion counts before any rearrangement.

A real player can always leave the tiles untouched. The extra freedom
includes changing the locations of the smaller tiles and combining or
splitting them on paper. The [earlier experiment](barrier.md) also
allowed an arbitrary new layout on entering k = 14. The
[two-rank version](https://github.com/HEIGE-PCloud/threes/blob/8ece1b9796375555ee9df4ffa9ba13b65703604b/experiments/win-bound/anchors.md)
preserved the positions of 3072 and 6144. The policies, pessimistic loss
charges and starting regions differ, so their numerical guarantees do
not measure the marginal cost of retaining another rank.

## From the deal to the first 3072

Write d = |D|. At X < 512 no 1536 exists and k ≤ 13. Use the canonical
multiset and any legal swipe. After insertion at most 14 cells are
occupied. At the first X ≥ 512, X is at most 543 since even a bonus could
add at most 32 units. Put two 768s in the first two cells of the top row
and use the canonical remainder. Swipe left, making a 1536 in the corner.

Until X reaches 1024, keep that 1536 fixed. The remainder is too small
to make a second one. At k ≤ 12 place a smaller tile beside a vacancy
so a left swipe moves it. There is at least one smaller tile because the
previous placement always supplies one. At k = 13 put all three holes in
the third column in the first three rows, with the canonical tiles in the
remaining cells. Swipe left. Two of the three vacancies in the rightmost
column remain after insertion, both above the occupied bottom cell.

The only possible k ≥ 14 below 1024 is X = 1023, d = 4. It must be
entered from k = 13. The preceding construction allows an up swipe with
the corner unchanged. Every possible insertion increases X since a
further majority small is impossible. There is still at least one vacant
cell. The first X ≥ 1024 is at most 1087.

Place two 768s to the right of the 1536. Two left swipes make a second
1536 and then the first 3072. Neither incoming tile can interfere. Their
combined contribution is at most 128 units. Keep the corner fixed until
the next ordinary deck boundary, using the canonical remainder and the
same left-swipe construction. This adds at most 12 ordinary units and
two bonuses of at most 128 units each. Throughout this interval X ≤ 1483,
so the remainder is below 512, and k ≤ 13 since X has at most nine set bits.

The first boundary after forming 3072 has even X ≥ 1026. The last
ordinary card of a complete deck always increments X, and the freshly
inserted smaller tile rules out a board consisting solely of 3072.
The bonus cycle is active. We take the worst case over all 229 even
values from 1026 through 1482 and all 41 cycle states.

## The position rule

[anchors.rs](anchors.rs) tracks the following top-row prefixes starting
in the upper left. Other cells may contain smaller tiles. The remaining
amount is X minus the units in the prefix. When adding a 1536, put two
768s after the prefix and merge them. Keeping the same prefix still
requires a legal move.

| Tracked tiles | X range checked | What to do on the next swipe |
|---|---|---|
| 3072 | 1026–1663 | Append 1536 if X ≥ 1536 |
| 3072, 1536 | 1536–2175 | Append 1536 if X ≥ 2048 |
| 3072, 1536, 1536 | 2048–2303 | Merge the two 1536s |
| 3072, 3072 | 2048–2431 | Merge into 6144 |
| 6144 | 2048–2815 | Append 1536 if X ≥ 2560 |
| 6144, 1536 | 2560–3327 | Append 1536 if X ≥ 3072 |
| 6144, 1536, 1536 | 3072–3583 | Merge the two 1536s |
| 6144, 3072 | 3072–3839 | Append 1536 if X ≥ 3584 |
| 6144, 3072, 1536 | 3584–4095 | Keep all three |

The verifier checks the X ranges for all eligible increments. It uses the
actual maximum at hint time, including during the sequence that produces
6144. Before the crowded region, the layouts use d majority smalls and
the binary decomposition of the remaining units, separating out any
required pair of 768s first. Swapping the names of 1 and 2 preserves
all pairs and moves.

## Testing entry from earlier boards

At k ≤ 12 the verifier requires a legal swipe that leaves at least two
vacant cells before insertion and has exactly the prescribed next prefix.
A position without any smaller tile is excluded because every completed
turn inserts one. One new tile raises k by at most one.

At k = 13 there are 393 cases of (X,d,prefix) in the checked ranges.
Eight explicit permutations cover them. Each layout is selected **before**
seeing the ordinary hint or bonus triple. For each possible hint there
must be one direction that works for every eligible position and every
uncharged candidate in that hint. The first layout covers 327 cases.

One case needs an extra loss charge. At X = 3835, d = 3 with tracked
prefix 6144, 3072, count an incoming 768 as a loss. This costs its full
conditional probability even if a way to survive it exists. The direction
for the other candidates is still shared across their window.

At k ≥ 14 use the resulting board exactly, including the new card and all
earlier tile positions. Check the full tree of ordinary continuations until
k drops below 14. For each ordinary hint there must be a safe direction
for all spawn positions. Allow every ordinary order consistent with d ≤ 4
and charge every k = 16 outcome as a loss. On the first turn at k = 14,
require a single direction realizing the next tracked prefix for every
bonus leading back below 14. Charge all other bonuses during the visit as
losses. The recursion terminates because every ordinary insertion increases
X or increases d at fixed X.

## Completing the real merge

The first crossing of X = 4096 starts at X ≥ 3840, with tracked prefix
6144, 3072, 1536. Afterwards X ≤ 4351 so k ≤ 1 + 8 + 4 = 13. One last
reconfiguration of smaller tiles is allowed. The case (4351,4) is
impossible since it requires a bonus of 256 units from the already lost
(4095,4). Thus two 768s plus the remaining binary units and excess smalls
fit in the 13 other cells.

Put the two 768s directly below the 1536, then swipe **up, up, left,
left** without any further rearrangement. The first two swipes give
the top row 6144, 3072, 3072 and one other cell. The next two produce
12288. The verifier uses the project's actual [board](../../src/game/board.rs)
and [block](../../src/game/block.rs) implementations. It checks all 1279
remaining crossing cases against all eligible positions and all eleven
incoming values at every swipe, even allowing sequences that the decks
would never generate.

## Probability and reproduction

The [prefix recurrence](prefix.md) now carries the nine positional states
and a bit for whether the crowded visit was already in progress. The
witnesses guarantee survival outside charged outcomes, so averaging the
charges requires no assumptions about which legal spawn position is
picked. The program averages by remaining card counts, actual bonus cycle
and overlapping triples. It rounds **up** at every division. The largest
loss bound over the starting states is 5691965619787 / 10^15.

```sh
mkdir -p ../../target
rustc --edition=2024 -O -C overflow-checks=yes anchors.rs -o ../../target/anchors
../../target/anchors
```
