# Which bonuses force a loss or a larger maximum?

With the same information, normal deal and rules as the
[original bound](README.md), the two additional steps give

| Constraints included | Upper bound on P(win) |
|---|---:|
| [Consecutive positions with k = 15](consecutive.md) | 0.998801385874331 |
| Weighted misses, including the forced 3072 pair | 0.998793588717713 |
| Also constrain the next swipe when the maximum is held down | **0.998793550808452** |

The final loss bound is 1206449191548 / 10^15. These are bounds on
optimal play, with no assumption about the performance of a trained model.

## When the largest tile must merge

Recall the [cell counts](prefix.md#counting-occupied-cells). The uncapped
minimum is k. The minimum when all printed values are at most M = 3m
is K(m). On any swipe that keeps the cap, at most 15 tiles remain before
insertion.

Suppose k = 15, M = 3072 and X ≥ 2048. The canonical board has a 6144.
The only way to fit the current tiles in 16 cells without it is to split
that tile into two 3072s. There may also be a third 3072 in the canonical
multiset. Every legal swipe must merge two of them. None of the 3072s
or the resulting 6144 can be a bonus match. Enumerating the positions of
just these two or three copies and removing them and the merge output from
the [match masks](prefix.md#enumerating-the-sets-of-possible-matches)
gives at least 3 misses across the 15 equally likely outcomes, even allowing
all seven eligible bonus ranks. The earlier general calculation only
guaranteed 2 with all ranks present.

## A constraint that starts below k = 14

Now suppose k < 15 but K(m) = 15. This is possible even at small k.
For example X = 2559 and d = 2 give k = 12 and K(512) = 15.
Here 2559 = 4 × 512 + 511, and 511 has nine set bits.

A swipe that keeps M must leave exactly the capped canonical multiset.
The only repeated powers are copies of m. There is exactly one spawn
position. Unless the incoming bonus matches a neighbor, after insertion
the board is full and the only possible merge on the **next** swipe
doubles the maximum. If none of these pairs is adjacent, the player
loses immediately.

For counting matches we can still use the 824 patterns of the original
geometry calculation. Give the repeated copies of m distinct placeholder
identities. This leaves every direction that keeps the maximum unchanged
acting exactly as before, because no such direction merges two m tiles.
If the board started full it differs from the capped canonical multiset by
one split. Include the split of m itself as a possibility. The extra
identities can only increase the number of potential bonus matches.
Directions that already double M count as misses for this argument,
regardless of whether the incoming tile finds a neighbor.

We only use this refinement when a bonus occurs with r > 1. The next
opportunity is then spent and **the next hint is ordinary**. Let C(t,m)
be the table's continuation loss bound after inserting bonus t with
maximum 3m. On a miss we may use C(t,2m) in both cases.

1. The maximum already doubled. This is the ordinary child lookup.
2. The maximum stayed at 3m. Either play ended, or the next swipe must
   double it. Compare to the table entry with maximum 6m. The next
   ordinary hint has exactly the same probabilities. That entry can
   choose to keep 6m, giving the same next maximum as the forced swipe
   and the same ordinary counts and clock. This choice is feasible in
   the relaxation because K(2m) ≤ 15 after insertion. Indeed 2m ≤ X
   follows from K(m) > k, and combining a pair of m tiles saves at least
   one cell on a board of at most 16. The entry may have even better
   options, so its loss lower bound remains valid. If insertion already
   reached 4096 units we just use zero.

The argument needs only the ordinary branch of that child. A bonus there
could have different windows under the two maxima, which is why we keep
the previous calculation at r = 1.

## Weighting misses by continuation value

For each bonus rank i let bᵢ be a lower bound on loss for any outcome,
and fᵢ a lower bound if that outcome misses.

* At k = 15 the swipe must reach the canonical maximum. Use its child value
  for bᵢ and 1 for fᵢ.
* In the capped case use min(C(t,m), C(t,2m)) for bᵢ and C(t,2m) for fᵢ.

The base value is deliberately allowed to depend on the individual rank.
This only gives the player more freedom. Keep the original window-level
recursion too, taking the larger of the two lower bounds.

Sum bᵢ over the 3w equiprobable (window, rank) pairs, counting repeated
ranks with their actual multiplicity. If the corresponding bit of X is
absent, a match is impossible and we can directly charge fᵢ instead.
On the other ranks a miss costs at least the increment fᵢ − bᵢ **above
the base bound**. To lower-bound the sum of these increments, sort the
distinct positive increments into levels t₁ < … < tₙ with t₀ = 0.
For each level tⱼ let Sⱼ contain the eligible ranks with increment ≥ tⱼ.

For each subset S, [pressure.py](pressure.py) finds a lower bound on
misses **within S**. It counts only the outcomes in S, maximizes matches
in S over the same masks as before, and subtracts. The calculation allows
a different best layout for each S. The bound for each S holds for every
actual layout simultaneously. We can also use any previously proved total
miss count minus the number of outcomes outside S. Take the larger bound
and call it N(S). Add

    sum over j of (tⱼ − tⱼ₋₁) × N(Sⱼ).

Every actual missed outcome contributes its increment exactly once when
split into these layers. This avoids double counting a forced loss that
already has a high continuation value. Divide the resulting sum by 3w
as in the original recursion.

## Reproduction

Follow the [prefix checks](prefix.md#reproduce-and-check). The
[subset table](subsets.rs) covers 16 + 32 + 64 + 128 + 256 = 496 subsets.
The [checker](check.rs) recomputes each threshold set separately instead
of removing ranks in sorted order as the solver does. It checks the
integer Bellman inequalities over all 39,019,700 entries plus 1,968
conditional entries for each of the two new variants. See
[recorded output](prefix-checks.txt).
