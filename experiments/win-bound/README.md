# An unavoidable loss in standard Threes

For a normal start, under the shuffled-deck probability law implemented by the
project, let P★ be the supremum over policies of the probability of creating
12,288. The strongest result here is **P★ ≤ 0.998778778920777**.

1. There is a positive-probability event on which **every** player loses.
   Everything can be sampled in advance, even the choices which go unused.
   The argument works with any placements, even with advance knowledge.
2. A separate finite calculation proves **P★ ≤ 0.999205681839841** for
   players with the game's information. This counts just one family of
   forced losses.
3. The [card-by-card calculation](prefix.md) adds swipe and placement
   constraints. It rules out a 99.9% win rate even under generous assumptions.
4. [Consecutive swipes](consecutive.md) constrain which matches are possible
   after an edge insertion.
5. [Weighted misses and forced doubling](pressure.md) also account for
   positions in which keeping a lower maximum leaves too little room.
6. [Tracking the split pair and its output](positions.md) tightens the
   bound by fixing the values at their post-swipe positions. The
   attainable win rate remains unknown.

[A limit of this method](barrier.md) shows why extending the geometry
calculation only to k ≥ 14 cannot get the ceiling below 99%. It uses
three explicit layouts checked against the project's real swipe code.
[Tracking 1536, 3072 and 6144 from the normal deal](anchors.md) still permits
99.43% in a relaxation that can reconfigure smaller tiles at k ≤ 13.

The [Rust rules](https://github.com/HEIGE-PCloud/threes/tree/5e5a5aaafbf2d907aa3e314e0c1724bb74e1095a/src/game) are from commit `5e5a5aa`, especially `state.rs`, `board.rs`, `block.rs` and `deck.rs`. This is a statement about the ideal
independent shuffles and conditional uniform choices described by those rules.
It does not count seeds of the finite Rust or JAX pseudorandom generators or
verify a commercial app's implementation. The result assumes no restarts,
undo, boosts or skipping unfavorable deals. A strategy wins only by making
12,288. The proof does not need a probability law for initial or later
placement, provided those placements do not reveal future random draws.

## 1. A board that must lose

Use printed tile values, which add under merges. Let D be the number of
ordinary ones drawn minus the number of ordinary twos drawn, including the
opening deal. It is also the current difference on the board. Only the
merge 1+2 removes ones and twos, removing one of each.

Define X in units of three by

    X = number of ordinary threes drawn
        + min(number of ones drawn, number of twos drawn)
        + sum of all bonus tile values / 3.

We can calculate this directly from a board by
pairing as many ones and twos as possible on paper. Count each pair as one
unit, add all larger tiles divided by three, and set the remaining |D| small
tiles aside. Each other unit-carrying item is a power of two in these units.
X never decreases. A win requires X ≥ 4096, including on a winning swipe
before its incoming tile.

**Trap.** If X = 4095 and |D| = 4, the player has already lost or must lose
on this draw, regardless of the layout. Indeed,

    4095 = 2^12 − 1 = 1 + 2 + 4 + … + 2048.

Every power-of-two representation needs at least twelve terms. Combining
duplicate terms until reaching binary notation proves this, and equality
requires twelve distinct terms. Four unmatched small tiles leave only twelve
cells on the 4×4 board. Even a single unmerged 1 and 2 pair would use two
cells for one term and exceed the capacity. So the board must have four
identical small tiles, together with exactly one of each of

    3, 6, 12, 24, 48, 96, 192, 384, 768, 1536, 3072, 6144.

There are no empty cells and no legal pairs, even if tiles could be
rearranged. This is a necessary multiset for every surviving trajectory.
No reachability assumption about a particular layout is needed.

## 2. A precommitted losing event from the normal opening

This example accounts for the rule that the largest tile affects bonus
availability and value. The same random instructions apply on every branch.
The realized tile sequence may differ when the player changes eligibility.

* Ordinary draws come in decks of twelve, four each of 1, 2 and 3. The
  initial nine tiles count toward the first deck. Leave the first 441 decks
  entirely unrestricted. In deck 442 require the first seven ordinary cards
  to contain four ones and three threes, or four twos and three threes,
  in any order. This has probability 1/99.
* Put each of the first 264 bonus opportunities first in its 21-slot cycle.
  Their move numbers are 23, 44, 65, …, 5,546. No further bonus can occur
  before move 5,567.
* At opportunity k, if eligible, require the lowest legal bonus window,
  except at opportunities 256–264, when the required window is [12,24,48].
* At actual bonus j, require the lowest value of the window, except for
  actual bonuses 247–255, when the required value is the middle one.

The last two lists deliberately use different counters. To realize them with
independent random variables, pre-sample one independent uniform random
ordering of the six possible window indices per opportunity, indexed from
lowest. Take the first available index. Separately pre-sample one independent
uniform ordering of three candidate indices per **actual** bonus, also indexed
from lowest. Take the first available index. This exactly implements uniform
selection among the available windows and among the displayed values,
including shorter windows. The event asks for the specified choice to come
first in each random ordering. Unused orderings may be constrained too.
This gives probability at least 1 / (99 × 378^264) for this particular
construction, where 378 = 21 × 6 × 3. The much larger quantitative bound
below uses many more ways to hit the trap.

### Why the instructions are legal

The largest tile never decreases. Consequently the missed opportunities
form an initial run of length m. If the first eight were missed, the ninth
comes after 190 successful moves and 199 ordinary tiles including the deal.
Sixteen complete decks plus seven cards have total printed value at least
391. A board with maximum at most 24 can hold only 384. Thus any surviving
player has m between 0 and 8 inclusive. By opportunity 247, the total
printed mass exceeds 16 × 96 even if every incoming tile is worth just 1.
A survivor has maximum at least 192, so both required three-card windows
are then legal. For earlier small maxima the lowest legal window always
includes 6.

### Why early missed bonuses cannot save the player

At opportunity k after the misses, the actual bonus number is j = k − m.
There are 264 − m bonuses, initially counted as 6 each. Nine higher windows
double the value. Nine middle choices also double it. The two exceptions
overlap exactly m times because the middle choices occur at opportunities
247 + m through 255 + m. A double exception pays 24 rather than 12 and
contributes one more 6 beyond the two individual increases. Hence

    bonus mass = 6 × [(264 − m) + 9 + 9 + m] = 1,692.

After 441 full ordinary decks and seven more ordinary cards, together with
all 264 opportunities, the number of successful moves would be

    441 × 12 + 7 + (264 − m) − 9 = 5,554 − m.

This lies between 5,546 and 5,554, so exactly those 264 opportunities have
occurred. For m = 8 the final draw is itself a bonus. The opening nine cards
were already included. Each full ordinary deck contributes eight units.
Therefore

    X = 441 × 8 + 3 + 1,692 / 3 = 4,095,     |D| = 4.

There cannot have been an earlier win because X is monotone. More formally,
if a win is alleged before opportunity nine, there is too little total
mass. After opportunity nine, the number of missed bonuses is fixed.
Extend the prescribed draws on paper to the indicated move. X at the
alleged win would have to be at least 4,096, contradicting the final count.
Every strategy must lose by the given deadline. This proves the strict
impossibility of a sure win independently of the numerical computation.

## 3. The original deck-level probability bound

The calculation below gives the player advantages that can only help it
avoid the trap. It discards all positional losses, grants victory as soon
as X ≥ 4,096, and permits the player to choose the largest tile used for
bonus probabilities from a range of possibilities. A player who already
lost in the real game cannot do better than this relaxed player.

### Starting region

Look immediately after completing ordinary decks, before the next hint is
drawn. At such a boundary X is even. A deck contributes 8 units plus at
most two bonuses of at most 256 units each. Three opportunities require
more than twelve ordinary draws between the first and third. Thus the
first ordinary boundary above 2,048 lies in the even range 2,050–2,568.
Every winning path must pass such a boundary, since the increase per deck
is at most 520 units even in the deck where a win first becomes possible.
Paths terminating earlier are losses. At this boundary D = 0 and the
printed sum is 3X > 16 × 384, so a surviving player has largest tile
at least 768. The bonus cycle is already active.

A state consists of the boundary value x, the bonus-cycle state r, and a
lower bound on the maximum tile. Positive r means r slots remain and the
single opportunity is pending, uniformly placed in those slots. Negative
r means −r slots remain and the opportunity was used. A reset gives +21.
The 41 possible signs and counts include every real carry-in state. Even
if the player does not know that state exactly, revealing it can only help.

### Reducing the next ordinary deck to two bits

The ordinary deck is fresh. To have |D| = 4, its prefix must include all
four of one small type and none of the other. The contribution of that
prefix to X is then the number of threes it contains. Because x and every
bonus are even, this number must be odd to reach 4,095. Thus we need check
only two prefixes.

| Ordinary cards so far | Required contents | Required x plus bonuses this deck |
|---|---|---:|
| 5 | four identical smalls and one three | 4,094 |
| 7 | four identical smalls and three threes | 4,092 |

The four possibilities for neither, first only, second only and both
have probabilities 680/693, 6/693, 6/693 and 1/693. Each prefix event has
probability 1/99. Given the first event, the second requires two of the
three remaining threes in the next two slots, probability 1/7. If a
bonus arrives after exactly five or seven ordinary draws we check for a
trap before and after it. This also handles adjacent bonuses.

### The relaxed player's decisions

For each deck we disclose both bits and the timing of all bonuses up to
the twelfth ordinary draw. We never disclose a bonus window or value before
the player chooses the maximum for that bonus. Future cycles beyond this
deck remain unobserved. Given a pending opportunity that falls beyond
the boundary, it is still uniform in the remaining slots.

For a largest tile M of 768, 1,536, 3,072 or 6,144 there are respectively
3, 4, 5 or 6 legal windows. In units of three, the possible bonus values
are 2, 4, 8, 16, 32, 64, 128 and 256. With w windows the distribution is
the uniform mixture of the first w overlapping triples. For each bonus
the relaxed player may choose any of these maxima at least as high as
its previous choice. It can copy the real maximum if desired. The opening
lower bound is 768. Every real surviving path has nondecreasing maxima.
At and beyond X = 4,096 the calculation assigns zero loss even if no win
has happened yet.

For each fixed within-deck timing and pair of bits, work backwards from
the next deck boundary. If the base plus bonuses so far is y, use the
following rules in order.

1. Return zero if y ≥ 4,096. Return one if the current interval contains
   a flagged prefix with the required base in the table.
2. When no bonuses remain in the current ordinary deck, look up the next
   boundary at y + 8 with its updated cycle state and maximum lower bound.
3. Otherwise take the minimum over permitted maxima of the expected
   continuation after the next bonus. Add its value to y and update the
   maximum lower bound to the chosen maximum.

Average over timings and bits at the boundary. No missing positional
information can improve the real player's chances over this relaxation.
The recursion terminates because every bonus and every completed ordinary
deck increases the base. A boundary or segment with y below 4,096 can
already have passed the winning threshold through ordinary draws within
that deck. This cannot create a spurious counted trap since actual X never
decreases and each trap is tested at exactly X = 4,095.

### Reproduction and scope

Run in this directory with Python 3.9 or later, using only the standard
library. Leave assertions enabled.

```sh
python3 verify.py
python3 bound.py --free
```

`bound.py` stores probabilities in units of 10⁻¹⁵. All divisions round down
and all operations are monotone, so every entry is a lower bound on loss.
`verify.py` checks the nine cases of the construction. It separately
enumerates bonus schedules by counting remaining ordinary slots, uses
closed-form flag probabilities, computes the exact integer numerator
for up to two nested bonus choices, then checks all 167,772 boundary
inequalities against the table. The verifier shares the table and rules
with the solver. It is an arithmetic cross-check, not a formal proof of
the translation from the game rules.

Taking the minimum over all possible starting boundaries and cycle states
gives loss probability at least 794318160159 / 10^15. The minimum in this
relaxation occurs at x = 2568 and r = −20. The bound holds even if this
combination is unreachable. Dropping the monotonicity constraint on the
chosen maximum gives the weaker lower bound 555447414957 / 10^15.

This yields an upper bound, not a solved game. The exact optimum requires
accounting for the geometry of legal swipes, information available when
choosing them, and other ways to lose. The [stronger calculation](prefix.md) rules
out 99.9% and leaves 99% open.
