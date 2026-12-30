# A ceiling below 99.9% for optimal play

For the next improvement, see [consecutive swipes](consecutive.md).

For the [standard rules and assumptions](README.md), the probability of
creating 12,288 from a normal deal under **any** strategy using game
information satisfies

    P(win) ≤ 1 − 1192778011223 / 10^15 = 0.998807221988777.

The argument is a finite computation with exact integer inequalities. It
also applies if a player can see the remaining deck counts and bonus cycle
state. It requires hidden future draws, including the random choice within
a displayed bonus hint. The [precommitted losing event](README.md#2-a-precommitted-losing-event-from-the-normal-opening)
is a separate argument that works even with advance knowledge.

## What changes the bound?

Each row adds restrictions to the previous card-by-card calculation. In all
four rows a player wins for free on reaching 4,096 units, even if the tiles
are far from making 12,288.

| Calculation | Upper bound on P(win) |
| --- | ---: |
| Earlier deck-level calculation, for reference | 0.999205681839841 |
| Capacity, with a feasible current maximum and no advance notice of future hints | 0.999015869614128 |
| Swipe, requiring room to insert a tile and at most one doubling | 0.998973853395983 |
| Edge, using four directions and at most three neighbors | 0.998893154605027 |
| Geometry, enumerating the possible sets of matches across directions | **0.998807221988777** |

Even the Swipe row rules out 99.9% without the geometry enumeration. None
of these figures says how close any feasible strategy comes to the ceiling.

## Counting occupied cells

Use [X and D](README.md#1-a-board-that-must-lose) from the original proof.
X counts units of three after pairing ones with twos on paper. D counts
excess ones over twos. Both are invariant under swipes before insertion.
Write d = |D|. If the largest printed tile is M = 3m then m is a power of
two in the region of interest. The fewest occupied cells needed under this
cap, ignoring position, is

    K(m) = d + floor(X / m) + popcount(X mod m).

Pair the smalls on paper and repeatedly combine equal powers below m.
The only possible final multiset has floor(X / m) copies of m and the
binary expansion of the remainder, together with d excess smalls. Each
combination saves one cell. This proves the formula and gives the uncapped
minimum k = d + popcount(X). At this minimum the multiset is unique,
called canonical below, with no legal pairs. If k = 16 and X < 4096,
every such board is full and lost.

## Where to start counting

Observe a state after placement and **before** preparing the next hint.
Take the first ordinary deck boundary with X > 1024. Each full ordinary
deck adds 8 units. At most two bonuses can occur during twelve ordinary
draws, since three opportunities would span at least one full intervening
21-slot cycle with 20 ordinary draws. Each bonus before a win contributes
at most 256 units. Thus this boundary has even X in [1026,1544]. Every
winning trajectory must reach it, since even a partial deck starting at
X ≤ 1024 cannot get to 4096. Any earlier loss only helps the bound.

At a boundary D = 0. The printed total is 3X > 16 × 192, so M ≥ 384.
The 22-move delay has long expired and all future opportunities produce
bonuses. M never decreases. We take the minimum loss over **every**
boundary in this interval, every cycle state and all five maxima from 384
to 6144. This includes combinations that might be unreachable.

## The recursion

Keep (base, a, b, c, r, m), where a, b and c count ordinary ones, twos
and threes already placed from the current deck. Then

    X = base + min(a,b) + c,     d = |a − b|.

The even base counts completed ordinary decks in units of eight plus all
bonus units. At (4,4,4), add eight to base and reset all counts to zero.
An ordinary card at the next step is sampled in proportion to (4−a,4−b,4−c).

The sign of r records a pending (+) or spent (−) opportunity among |r|
remaining cycle slots. A pending opportunity occurs now with probability
1/r. A spent opportunity gives only ordinary cards. Consume one slot,
mark the cycle spent if a bonus occurs and reset to +21 when empty.
These conditional laws follow from independent uniform shuffles and hold
at the boundary selected above, which uses only past information.

Let L be a lower bound on loss for every history represented by a state.

* Assign L = 0 if X ≥ 4096. Otherwise an infeasible current maximum
  (m > X or K(m) > 16) gets a sentinel of 1. Such states represent no
  real board. Also return 1 for k ≥ 16.
* In the Swipe and stronger calculations allow the new maximum m′ to be m
  or 2m, with m′ ≤ X and K(m′) ≤ 15. A swipe moves each tile at most once,
  cannot merge a newly formed tile again, and leaves at least one empty
  edge cell. Even the largest offered bonus is smaller than M, so the
  incoming tile cannot change this choice. No allowed choice means loss.
  Capacity alone allows any listed m′ ≥ m.
* For each ordinary hint minimize child L over m′, incrementing the
  corresponding count. Average by the remaining multiplicities to get A.
* Given a bonus, there are w = 2, 3, 4, 5 or 6 equally likely windows for
  M = 384, 768, 1536, 3072 or 6144 respectively. In units of three they
  are the consecutive triples of 2, 4, …, m/8. For each displayed window,
  minimize **the sum of its three child values** over one shared m′.
  The swipe happens before the choice within the triple. A child adds
  the chosen bonus units to base without using an ordinary card. Sum
  across windows and divide by 3w to get B, subject to the floor below.
* For a spent opportunity return A. Otherwise return ((r−1)A + B)/r.

The real board may already be lost, or its actual swipe is among the
relaxed choices. Conditional on each outcome, the next bound holds
regardless of the placement. The recursion goes to a larger base or
consumes another ordinary card at the same base. Backward induction
therefore proves the claim for every state and every policy, including
randomized policies. An immediately terminal loss can always replace a
continuation with loss at most one.

## Why a bonus can force a loss even when X would cross 4096

Suppose k = 15 and X < 4096. Any valid swipe must leave exactly 15 tiles
before insertion, hence the canonical multiset. Each changed line ends
with a vacant edge cell, so exactly one line changed. The spawn cell is
determined by the board and direction. The board after insertion is full.
The only possible new pair involves the incoming tile itself. A bonus
**must** match a neighbor, or the player loses immediately. The swipe
could not already have won since X was too small before insertion.

The board is fixed before the bonus window is drawn. One direction has
at most three neighboring cells, so can cover all candidates of at most
one distinct triple. Even if the player chooses the direction separately
for each window, at least max(0,w−4) of the 3w equally likely pairs of
window and candidate must lose. This is the Edge row.

### Enumerating the sets of possible matches

[geometry.py](geometry.py) strengthens this count without enumerating
permutations of the large tiles. There are just three types of pre-swipe
board capable of moving.

1. With one hole the board is canonical. Enumerate its 16 possible holes.
2. A full board is one merge away from canonical. If a printed 3 is
   split into 1 and 2, there is one minority small tile. Enumerate its
   position and every nonempty subset of its neighbors occupied by the
   majority small type. There are 128 such patterns. Other majority
   tiles cannot merge on this swipe and can be given free, distinct
   identities. A board with no adjacent partner has already lost.
3. Otherwise one canonical power was split into two copies of its half.
   A third copy can already be present. Enumerate all choices of two or
   three cells, 120 + 560 patterns. Use a shared identity for the copies
   and a new identity for the merge output, which was absent before.

There can be no other pairs of equal powers in these patterns. Every
other cell gets a distinct placeholder, even when it is a small tile
that cannot really match a bonus. This can only help. In particular,
every real bonus value that can match in any direction corresponds to
one identity across **all** directions. The one-step swipe in
[board.rs](../../src/game/board.rs) cannot bring a nonadjacent pair
together and also merge it in the same swipe.

For each identity record a four-bit mask of the directions in which it
neighbors the unique spawn. A blocked direction contributes nothing.
Permuting the directions changes no optimum. The 824 patterns reduce to
15 distinct multisets of masks. Assign consecutive bonus ranks to distinct
identities or to no match. When assigning a rank, the previous two masks
suffice to score the newly completed window by taking the maximum number
of matches over its four directions. Maximizing this total over all
assignments and all signatures gives an upper bound on successful pairs.

Since d ≤ 4 and k = 15, at least 11 of the 12 low bits of X are set.
A missing candidate rank cannot match in the canonical board. The first
column of each row of [misses.rs](misses.rs) allows every candidate and
the remaining columns omit one candidate, lowest first. For example with
M = 6144, at least 3 of 18 outcomes lose even with all ranks present.
If the printed 24 is absent, at least 5 of 18 lose.

In the affected states replace B by the **maximum** of B and the certified
miss count divided by 3w. Adding the two could double count losses. Both
bounds hold conditional on the same pre-hint board and the bonus event.

## Reproduce and check

Run from this directory with Python 3.9+ (assertions enabled) and a recent
Rust compiler supporting edition 2024 with let chains and integer `is_multiple_of`. No
external packages, game simulations, GPU or model files are involved.

```sh
mkdir -p ../../target
python3 -B geometry.py
python3 -B consecutive.py
python3 -B pressure.py
python3 -B positions.py
rustc --edition=2024 -O -C overflow-checks=yes prefix.rs -o ../../target/prefix
../../target/prefix
rustc --edition=2024 -O -C overflow-checks=yes --test prefix.rs -o ../../target/check
../../target/check --nocapture
rustc --edition=2024 -O -C overflow-checks=yes barrier.rs -o ../../target/barrier
../../target/barrier
rustc --edition=2024 -O -C overflow-checks=yes anchors.rs -o ../../target/anchors
../../target/anchors
```

The [solver](prefix.rs) rounds down in units of 10⁻¹⁵. Every operation
preserves lower bounds. Its rolling buffer keeps 129 even bases because
the maximum single transition adds 256. The [checker](check.rs) reads
each completed row before reuse. It works from **remaining** ordinary
counts, computes the change in X directly, enumerates windows by their
top values and checks the unrounded update by cross multiplication.
For each nonterminal entry the stored integer is at most the update
on its children and less than two units below it. Overflow checks are
enabled even in optimized builds.

The checker visits 1535 × 124 × 41 × 5 = 39,019,700 entries including
terminals and infeasible states. It independently minimizes the starting
entries. The reported minimum occurs at X = 1544, r = −10, M = 384.
See [the recorded output](prefix-checks.txt). The arithmetic check shares
the solver's table and the enumerated miss counts. The arguments above
are still needed to justify the translation from the game rules.
