# Forced edge pairs across consecutive swipes

For the [same rules](README.md), keeping the effect of the preceding
swipe in the [prefix recursion](prefix.md) gives

    P(win) ≤ 1 − 1198614125669 / 10^15 = 0.998801385874331.

This uses the previous board only when both it and the current board
require at least 15 cells even after unrestricted merging on paper.
The restriction improves the local count considerably in some positions,
but the global gain is only about 0.00058 percentage points.

## Which pairs are forced?

Write k = popcount(X) + d as before and consider consecutive k = 15
positions below X = 4096. The first swipe had to leave the canonical
15 tiles, including exactly one of each power present in X. The inserted
tile had to land on an edge and beside a match, or the game ended.
The next board is full. Its only possible merges involve that tile.

Both before and after insertion there are only two possible types.

* d = 3 with X = 4095.
* d = 4 with X = 4095 − 2^j, for j from 0 through 11.

An additional majority small would increase k to 16. A minority small
must take d from 4 to 3 and add one unit to X. Hence X went from 4094
to 4095. In the resulting full board the minority tile is on an edge
and all its partners are majority smalls.

Otherwise the incoming printed tile was 3t for a power t of two from
1 to 256. A transition from d = 3 would cross the threshold. For d = 4
the difference of the two missing powers must equal t. The only way a
positive difference of powers of two is itself a power of two is when
the larger is twice the smaller. Thus X went from 4095 − 2t to 4095 − t.
There are exactly two copies of t on the board and at least one is on
an edge. Their merge produces the only copy of 2t. The original canonical
board had no 2t.

In both cases the previous canonical maximum was 2048 units. The current
printed maximum is 6144, so a bonus has 18 equiprobable (window, outcome)
pairs. The current X identifies the preceding insertion type uniquely
**given** that the preceding position also had k = 15.

## Counting unavoidable misses

[consecutive.py](consecutive.py) uses the same masks and single-step swipe
as [geometry.py](geometry.py), restricted to the two families above.
For equal pairs we remove the merge output from the freely assigned masks,
force its mask at rank 2t if eligible, and forbid a match at t. For small
pairs, the merge output 3 cannot match a bonus. Empty masks for impossible
directions only help the relaxed player. Maximizing over the remaining
assignments gives the following minimum miss counts out of 18.

| Previous insertion | 1 or 2 | 3 | 6 | 12 | 24 | 48 | 96 | 192 | 384 | 768 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Misses | 5 | 5 | 4 | 5 | 6 | 5 | 5 | 6 | 5 | 6 |

## Carrying the condition through the recursion

In addition to the ordinary loss table, keep a conditional entry for
k = 15, X ≥ 3839 and M = 6144. It assumes k was also 15 before the
preceding swipe. Use the maximum of the continuation bound, the
unrestricted geometry bound, and the applicable conditional miss count
divided by 18 on the bonus branch. When going to a child, use its
conditional entry only if the parent has k = 15 and the child qualifies.
This applies recursively across runs of any length and leaves all other
transitions unchanged. The starting minimum uses unconditional entries.

Run [the prefix checks](prefix.md#reproduce-and-check) and also run
`python3 -B consecutive.py` to regenerate and check [the counts](consecutive.rs).
The Rust checker visits all 39,019,700 ordinary entries and 1,968 conditional
entries. It infers the preceding rank from the absent bit, and requires a
conditional entry on every 15-to-15 transition. The minimum remains at
X = 1544, r = −10, M = 384. See [recorded output](prefix-checks.txt).
