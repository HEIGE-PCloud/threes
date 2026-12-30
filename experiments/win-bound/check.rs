//! Check the strongest table in place before the rolling buffer reuses each row.
//! Work from remaining ordinary cards and total X instead of drawn cards and
//! base. Bound the unrounded Bellman update with a single integer inequality.
use super::{
    Consecutive, Geometry, Linked, MISSES, Model, NEXT, Positions, Pressure, RANKED, SUBSETS,
    Weighted, solve,
};

const SCALE: u64 = 10_u64.pow(15);

#[derive(Clone, Copy)]
struct State {
    x: usize,
    left: [usize; 3],
    slots: usize,
    pending: bool,
}

impl State {
    fn value(self, table: &[[u64; 5]], m: usize, prior: Option<&Linked>) -> u64 {
        if self.x >= 4096 {
            return 0;
        }
        let [a, b, c] = self.left;
        let base = self.x + a.max(b) + c - 8;
        assert!(base.is_multiple_of(2) && base >= 1026);
        let row = (base % 258) / 2;
        let prefix = 124 - ((a * 5 + b) * 5 + c);
        if let Some(linked) = prior
            && self.x.count_ones() as usize + a.abs_diff(b) == 15
        {
            // A real 15-to-15 transition has a canonical maximum of 6144.
            assert_eq!(m, 2048);
            let sign = if self.pending { 1 } else { -1 };
            return linked[&(base, prefix, sign * self.slots as i32)];
        }
        let cycle = if self.pending {
            self.slots - 1
        } else {
            20 + self.slots
        };
        table[(row * 124 + prefix) * 41 + cycle][(m / 128).ilog2() as usize]
    }

    fn advance(mut self, bonus: bool) -> State {
        if self.slots == 1 {
            self.slots = 21;
            self.pending = true;
        } else {
            self.slots -= 1;
            self.pending &= !bonus;
        }
        self
    }

    fn draw(self, card: usize) -> State {
        let mut child = self.advance(false);
        // A 1 or 2 adds a unit only when its opposite was in excess.
        if card == 2 || self.left[card] > self.left[1 - card] {
            child.x += 1;
        }
        child.left[card] -= 1;
        if child.left == [0; 3] {
            child.left = [4; 3];
        }
        child
    }

    fn check(
        self,
        t: &[[u64; 5]],
        m: usize,
        claim: u64,
        rows: Option<&Linked>,
        consecutive: bool,
        model: Model,
    ) {
        assert!(claim <= SCALE);
        if self.x >= 4096 {
            assert_eq!(claim, 0);
            return;
        }
        let small = self.left[0].abs_diff(self.left[1]);
        let k = self.x.count_ones() as usize + small;
        // Each high bit requires 2^i / limit pieces instead of one.
        let possible = |limit: usize, room: usize| {
            let high = self.x >> limit.ilog2();
            high != 0 && k + high - high.count_ones() as usize <= room
        };
        let stay = possible(m, 15);
        let grow = possible(m * 2, 15);
        if !possible(m, 16) || !(stay || grow) {
            assert_eq!(claim, SCALE);
            return;
        }
        let best = |loss: &dyn Fn(usize) -> u64| {
            let mut v = 3 * SCALE;
            if stay {
                v = loss(m);
            }
            if grow {
                v = v.min(loss(m * 2));
            }
            v
        };
        let prior = if k == 15 { rows } else { None };
        let mut ordinary = 0;
        for (i, count) in self.left.into_iter().enumerate() {
            if count > 0 {
                let child = self.draw(i);
                ordinary += count as u64 * best(&|cap| child.value(t, cap, prior));
            }
        }
        let n = self.left.iter().sum::<usize>() as u64;
        let (num, den) = if self.pending {
            let mut window_sum = 0;
            let mut top = 8;
            let mut w = 0;
            let after = self.advance(true);
            while top <= m / 8 {
                window_sum += best(&|cap| {
                    [top, top / 2, top / 4]
                        .into_iter()
                        .map(|delta| {
                            State {
                                x: self.x + delta,
                                ..after
                            }
                            .value(t, cap, prior)
                        })
                        .sum()
                });
                top *= 2;
                w += 1;
            }
            let mut required = 0;
            if k == 15 {
                let mut column = 0;
                for rank in 1..=w + 2 {
                    if (self.x >> rank) & 1 == 0 {
                        assert_eq!(column, 0);
                        column = rank;
                    }
                }
                required = MISSES[w - 2][column];
                if model >= Weighted && m == 1024 && grow {
                    required = required.max(3);
                }
                if model >= Positions {
                    let row = (0..12)
                        .find(|i| self.x & (1 << i) == 0)
                        .map_or(0, |i| i + 1);
                    required = required.max(RANKED[row][usize::from(stay)]);
                }
                if consecutive {
                    assert_eq!(w, 6);
                    let arrival = if small == 3 {
                        0
                    } else {
                        (0..=8).find(|i| self.x & (1 << i) == 0).unwrap() + 1
                    };
                    required = required.max(NEXT[arrival]);
                }
                window_sum = window_sum.max(SCALE * required);
            }
            if (model >= Weighted && k == 15)
                || (model >= Pressure
                    && self.slots > 1
                    && k < 15
                    && stay
                    && grow
                    && !possible(m, 14))
            {
                // Independent integration by thresholds. Rebuild the selected
                // subset directly for every distinct positive cost.
                let mut penalties = [0; 8];
                let mut outcomes = [0; 8];
                let mut weighted = 0;
                for i in 0..w + 2 {
                    let delta = 2 << i;
                    let child = State {
                        x: self.x + delta,
                        ..after
                    };
                    let ordinary = best(&|cap| child.value(t, cap, prior));
                    let miss = if k == 15 {
                        SCALE
                    } else {
                        child.value(t, 2 * m, None)
                    };
                    let copies = (0..w)
                        .filter(|&start| (start..start + 3).contains(&i))
                        .count() as u64;
                    outcomes[i] = copies;
                    if self.x & delta == 0 {
                        weighted += copies * miss;
                    } else {
                        weighted += copies * ordinary;
                        penalties[i] = miss - ordinary;
                    }
                }
                for (i, &limit) in penalties.iter().enumerate() {
                    if limit == 0 || penalties[..i].contains(&limit) {
                        continue;
                    }
                    let lower = penalties
                        .iter()
                        .filter(|&&p| p < limit)
                        .copied()
                        .max()
                        .unwrap_or(0);
                    let mask = penalties.iter().enumerate().fold(0, |acc, (i, &p)| {
                        if p >= limit { acc | (1 << i) } else { acc }
                    });
                    let outside = (0..w + 2)
                        .filter(|&i| penalties[i] < limit)
                        .map(|i| outcomes[i])
                        .sum();
                    let forced = required.saturating_sub(outside).max(SUBSETS[w - 2][mask]);
                    weighted += (limit - lower) * forced;
                }
                window_sum = window_sum.max(weighted);
            }
            let slots = self.slots as u64;
            let outcomes = 3 * w as u64;
            (
                ordinary * outcomes * (slots - 1) + window_sum * n,
                slots * n * outcomes,
            )
        } else {
            (ordinary, n)
        };
        // The solver rounds down once within each branch and once when
        // mixing. The gap from the update on its own children is < 2 units.
        assert!(claim * den <= num && num < (claim + 2) * den);
    }
}

fn verify(model: Model, expected: u64) {
    let mut additional = 0;
    let mut checked = 0;
    let mut minimum = SCALE;
    let mut next = 4094;
    let result = solve(model, |base, table, linked| {
        assert_eq!(base, next);
        next -= 2;
        for code in 1..=124 {
            let [a, b, c] = [code / 25, code / 5 % 5, code % 5];
            let x = base + 8 - a.max(b) - c;
            for slot in 1..=41 {
                let s = State {
                    x,
                    left: [a, b, c],
                    slots: if slot <= 21 { slot } else { slot - 21 },
                    pending: slot <= 21,
                };
                for m in [128, 256, 512, 1024, 2048] {
                    // Read even the terminal entries without short-circuiting.
                    let claim = table[((base % 258) / 2 * 124 + (124 - code)) * 41 + slot - 1]
                        [(m / 128_usize).ilog2() as usize];
                    let rows = (model >= Consecutive).then_some(linked);
                    s.check(table, m, claim, rows, false, model);
                    if m == 2048
                        && let Some(rows) = rows
                    {
                        let r = if slot <= 21 {
                            slot as i32
                        } else {
                            21 - slot as i32
                        };
                        if let Some(&v) = rows.get(&(base, 124 - code, r)) {
                            assert_eq!(x.count_ones() as usize + a.abs_diff(b), 15);
                            assert!((3839..4096).contains(&x));
                            s.check(table, m, v, Some(rows), true, model);
                            additional += 1;
                        }
                    }
                    checked += 1;
                    if code == 124 && x <= 1024 + 8 + 2 * 256 {
                        minimum = minimum.min(claim);
                    }
                }
            }
        }
    });
    assert_eq!(next, 1024);
    assert_eq!(checked, 39_019_700);
    assert_eq!(minimum, result.0);
    assert_eq!(minimum, expected);
    println!(
        "{model:?} verified {checked} entries and {additional} conditional entries, minimum loss numerator {minimum}"
    );
}

#[test]
fn verify_bounds() {
    verify(Geometry, 1_192_778_011_223);
    verify(Consecutive, 1_198_614_125_669);
    verify(Weighted, 1_206_411_282_287);
    verify(Pressure, 1_206_449_191_548);
    verify(Positions, 1_221_221_079_223);
}
