//! Card-by-card upper bound on the probability of winning standard Threes.
//! Standalone, no crates required. See prefix.md for the relaxation.
use std::collections::HashMap;

// Conditional on the preceding position also requiring 15 cells. Such
// transitions can end only near 4095, at a maximum of 6144.
const NEXT: [u64; 10] = include!("consecutive.rs");
type Linked = HashMap<(usize, usize, i32), u64>;
const ONE: u64 = 1_000_000_000_000_000;
const MISSES: [&[u64]; 5] = include!("misses.rs");
type Values = [u64; 5];
const WON: Values = [0; 5];
const LOST: Values = [ONE; 5];
const SLOTS: usize = 41;
const PREFIXES: usize = 124;
const ROW: usize = PREFIXES * SLOTS;
// Use only even bases. The largest increment at a transition is 256.
const RING: usize = 129;
const MAXIMA: [usize; 5] = [128, 256, 512, 1024, 2048]; // in units of three

fn cells(x: usize, d: usize, cap: usize) -> usize {
    x / cap + (x % cap).count_ones() as usize + d
}
// Positive r means that the cycle's bonus opportunity is still pending.
fn idx(base: usize, deck: usize, r: i32) -> usize {
    let ri = if r > 0 { r - 1 } else { 20 - r };
    (base / 2 % RING) * ROW + deck * SLOTS + ri as usize
}
fn deck(a: usize, b: usize, c: usize) -> usize {
    25 * a + 5 * b + c
}
fn reset(r: i32) -> i32 {
    if r.abs() == 1 { 21 } else { r - r.signum() }
}
fn child(t: &[Values], linked: Option<&Linked>, base: usize, d: usize, r: i32) -> Values {
    let (base, d) = if d == PREFIXES {
        (base + 8, 0)
    } else {
        (base, d)
    };
    if base >= 4096 {
        WON
    } else {
        let mut v = t[idx(base, d, r)];
        if let Some(&bound) = linked.and_then(|rows| rows.get(&(base, d, r))) {
            v[4] = bound;
        }
        v
    }
}

#[derive(Copy, Clone, Debug, PartialEq, PartialOrd)]
enum Model {
    Capacity,
    Swipe,
    Edge,
    Geometry,
    Consecutive,
    Weighted,
    Pressure,
    Positions,
}
use Model::*;

const RANKED: [[u64; 2]; 13] = include!("positions.rs");
const SUBSETS: [&[u64]; 5] = include!("subsets.rs");

// Sum a base cost on every outcome, then integrate the lower bound on
// miss counts over increasing levels of the additional cost of a miss.
fn weighted(x: usize, j: usize, bonus: &[Values], fatal: bool, minimum: u64) -> u64 {
    let w = j + 2;
    let mut penalties = [(0u64, 0usize); 8];
    let mut value = 0;
    let mut available = 0;
    let mut absent = 0;
    for i in 0..w + 2 {
        let freq = (i + 1).min(3).min(w + 2 - i) as u64;
        let (normal, miss) = if fatal {
            // A k=15 swipe has exactly one possible maximum after sliding.
            (bonus[i][(x.ilog2() - 7) as usize], ONE)
        } else {
            (bonus[i][j].min(bonus[i][j + 1]), bonus[i][j + 1])
        };
        if x & (2 << i) == 0 {
            penalties[i] = (0, i);
            absent += freq;
            value += freq * miss;
        } else {
            value += freq * normal;
            penalties[i] = (miss - normal, i);
            available |= 1 << i;
        }
    }
    let mut left = minimum.saturating_sub(absent);
    let mut previous = 0;
    penalties[..w + 2].sort_unstable();
    for &(cost, i) in &penalties[..w + 2] {
        if available & (1 << i) == 0 {
            continue;
        }
        value += (cost - previous) * left.max(SUBSETS[j][available]);
        previous = cost;
        available ^= 1 << i;
        left = left.saturating_sub((i + 1).min(3).min(w + 2 - i) as u64);
    }
    value
}

fn decision(
    model: Model,
    x: usize,
    diff: usize,
    ordinary: &[Values],
    bonus: &[Values],
    r: i32,
    arrival: Option<usize>,
) -> Values {
    let mut output = LOST;
    let k = cells(x, diff, 4096);
    if k >= 16 {
        return LOST;
    }
    for (j, cap) in MAXIMA.into_iter().enumerate() {
        if x < cap || cells(x, diff, cap) > 16 {
            continue;
        }
        // Select the new largest tile after seeing the hint, before insertion.
        let mut allowed = [false; 5];
        for l in j..5 {
            allowed[l] =
                model < Swipe || (l <= j + 1 && MAXIMA[l] <= x && cells(x, diff, MAXIMA[l]) <= 15);
        }
        if !allowed.contains(&true) {
            continue;
        }
        // One ordinary value per entry, repeated by multiplicity.
        let ordinary_loss = ordinary
            .iter()
            .map(|v| (j..5).filter(|&l| allowed[l]).map(|l| v[l]).min().unwrap())
            .sum::<u64>()
            / ordinary.len() as u64;
        if r < 0 {
            output[j] = ordinary_loss;
            continue;
        }
        let windows = j + 2;
        let mut sum = 0;
        for w in 0..windows {
            let value = (j..5)
                .filter(|&l| allowed[l])
                .map(|l| bonus[w][l] + bonus[w + 1][l] + bonus[w + 2][l])
                .min()
                .unwrap();
            sum += value;
        }
        if model >= Edge && k == 15 {
            // With one cell available only a neighboring match can avert
            // immediate loss. At most four hints can have three matches.
            let misses = if model == Edge {
                windows.saturating_sub(4) as u64
            } else {
                // The 15 tiles are canonical. At most one bit of X can be
                // missing from ranks 0..11, since diff <= 4.
                let missing = (0..windows + 2).find(|&i| x & (2 << i) == 0);
                MISSES[j][missing.map_or(0, |i| i + 1)]
            };
            // When the highest bit is split, neither its halves nor
            // their merge can be bonus matches. See pressure.py.
            let misses = if model >= Weighted && j == 3 && x >= 2 * cap {
                misses.max(3)
            } else {
                misses
            };
            let misses = if model >= Positions {
                let row = (4095 - x).checked_ilog2().map_or(0, |bit| bit as usize + 1);
                misses.max(RANKED[row][usize::from(x < 2 * cap)])
            } else {
                misses
            };
            let misses = if j == 4
                && let Some(i) = arrival
            {
                misses.max(NEXT[i])
            } else {
                misses
            };
            // These are two bounds on the same event. Do not add them.
            sum = sum.max(misses * ONE);
            if model >= Weighted {
                sum = sum.max(weighted(x, j, bonus, true, misses));
            }
        } else if model >= Pressure && r > 1 && cells(x, diff, cap) == 15 {
            // Keeping this maximum twice requires a match on this swipe.
            assert!(allowed[j] && allowed[j + 1]);
            sum = sum.max(weighted(x, j, bonus, false, 0));
        }
        let bl = sum / (3 * windows as u64);
        output[j] = (ordinary_loss * (r - 1) as u64 + bl) / r as u64;
    }
    output
}

// The three card counts are drawn counts. A child either has a larger
// base or more cards drawn at the same base. A full deck adds eight units.
fn solve(
    model: Model,
    mut inspect: impl FnMut(usize, &[Values], &Linked),
) -> (u64, usize, i32, usize) {
    let mut t = vec![WON; RING * ROW];
    let mut linked = Linked::new();
    let mut worst = (ONE, 0, 0, 0);
    for base in (1026..4096).step_by(2).rev() {
        for a in (0..5).rev() {
            for b in (0..5).rev() {
                for c in (0..5).rev() {
                    let d = deck(a, b, c);
                    if d == PREFIXES {
                        continue;
                    }
                    let x = base + c + a.min(b);
                    let diff = a.abs_diff(b);
                    let tight = model >= Consecutive && x < 4096 && cells(x, diff, 4096) == 15;
                    for r in -20..=21 {
                        if r == 0 {
                            continue;
                        }
                        let value = if x >= 4096 {
                            WON
                        } else {
                            let prior = tight.then_some(&linked);
                            let mut ordinary = [WON; 12];
                            let mut i = 0;
                            for (drawn, stride) in [(a, 25), (b, 5), (c, 1)] {
                                if drawn < 4 {
                                    let v = child(&t, prior, base, d + stride, reset(r));
                                    ordinary[i..i + 4 - drawn].fill(v);
                                    i += 4 - drawn;
                                }
                            }
                            let mut bonus = [WON; 8];
                            if r > 0 {
                                let next = if r == 1 { 21 } else { 1 - r };
                                for (i, entry) in bonus.iter_mut().enumerate() {
                                    *entry = child(&t, prior, base + (2 << i), d, next);
                                }
                            }
                            let at = |arrival| {
                                decision(model, x, diff, &ordinary[..i], &bonus, r, arrival)
                            };
                            let v = at(None);
                            if tight && x >= 4095 - 256 {
                                // For d=3 the last card was a minority small.
                                // For d=4 the missing bit gives its rank.
                                let kind = (4095 - x).checked_ilog2().map_or(0, |k| k as usize + 1);
                                let improved = at(Some(kind))[4];
                                assert!(improved >= v[4]);
                                linked.insert((base, d, r), improved);
                            }
                            v
                        };
                        t[idx(base, d, r)] = value;
                        if d == 0 && base <= 1544 {
                            for (j, &v) in value.iter().enumerate() {
                                worst = worst.min((v, base, r, j));
                            }
                        }
                    }
                }
            }
        }
        inspect(base, &t, &linked);
    }
    worst
}
fn main() {
    for model in [
        Capacity,
        Swipe,
        Edge,
        Geometry,
        Consecutive,
        Weighted,
        Pressure,
        Positions,
    ] {
        let (loss, x, r, j) = solve(model, |_, _, _| {});
        println!(
            "{model:?} X={x} r={r} M={} loss >= {loss}/10^15 P(win) <= 0.{:015}",
            3 * MAXIMA[j],
            ONE - loss
        );
    }
}

#[cfg(test)]
mod check;
