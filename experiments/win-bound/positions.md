# Which tile actually ends up next to the spawn?

The position and value of a merged pair constrain one another across
directions. Enforcing this gives the following computer-assisted bound
for the [standard game](README.md).

    P(win) ≤ 1 − 1221221079223 / 10^15 = 0.998778778920777.

The [earlier computation](pressure.md) used free identities when assigning
the ranks available for a bonus match. For instance, when two 24 tiles
merge, only a 48 can be assigned to the merge output. If there was a third
24, that remaining tile and the new 48 must be tracked separately. Their
positions depend on the chosen swipe, but their identities are fixed
before the bonus hint.

## Enumerating the cases

Use the same [824 patterns of holes and pairs](prefix.md#enumerating-the-sets-of-possible-matches)
at k = 15. For each pattern, [positions.py](positions.py) computes
one mask of directions for the remaining half, one for the output, and
a multiset of masks for all other potential matches. A bit is set only
if that tile is adjacent to the unique spawn after the corresponding
swipe. The same permutation of directions is applied to **all** the masks
when removing equivalent cases.

For k = 15 and X < 4096 either X = 4095 or exactly one of its twelve
low bits is missing. Write H for the highest set power. The only possible
current maxima in units of three are H and H/2. A single split can lower
the maximum by at most one rank. This gives 13 × 2 cases.

* With one hole the maximum must be H.
* Splitting a 3 requires bit zero to be set and leaves H unchanged.
* Otherwise the split changes 2t into t and t in units of three. Bit 2t
  must be present. The number of copies of t must equal two plus the bit
  for t. Removing 2t and including t must give the observed maximum.
  If t or 2t is in the candidate list, force its actual mask in the
  assignment. In particular two copies alone leave no match for t.

For the other ranks the same optimistic assignment as before is safe.
Previously traced holes and pairs fix which identities move. Filling the
remaining cells with free identities can only help. Optimize over the
remaining distinct assignments, allowing a separate best direction for
each hint. Subtract the greatest possible total hits from 3w, where w
counts bonus windows. A blocked board has no hits. The program omits it
when maximizing.

The resulting [miss table](positions.rs) is indexed by the missing bit
(no gap first, then 1, 2, 4, …, 2048) and then by the maximum (H/2, H).
For example at X = 4093, d = 4 and printed maximum 6144, the original
position count gave 3 unavoidable misses out of 18. Tracking which
tile the merge actually produces gives **4 out of 18**. At X = 4079 it
gives **5 out of 18**, up from 4.

Use the larger of this floor and the applicable earlier floors, including
the [conditional calculation](consecutive.md). It also supplies the total
count in [the weighted calculation](pressure.md). No independent losses
are assumed. The [persistent top-row experiment](anchors.md) is a separate
limit on a relaxation. The upper bound never requires a real player to
keep large tiles in that row.

Follow the [reproduction steps](prefix.md#reproduce-and-check).
The arithmetic checker recovers the missing bit from X directly and
selects the maximum column by testing whether a swipe could keep it.
It verifies 39,019,700 entries and 1,968 conditional entries. The new
minimum occurs at X = 1536, r = −14 and printed maximum 384 in the relaxed
starting region. See the [verification transcript](prefix-checks.txt).
