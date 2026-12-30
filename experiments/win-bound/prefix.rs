//! Card-by-card upper bound on the probability of winning standard Threes.
//! Standalone, no crates required. See prefix.md for the relaxation.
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
fn child(t: &[Values], base: usize, d: usize, r: i32) -> Values {
    let (base, d) = if d == PREFIXES {
        (base + 8, 0)
    } else {
        (base, d)
    };
    if base >= 4096 {
        WON
    } else {
        t[idx(base, d, r)]
    }
}

#[derive(Copy, Clone, Debug, PartialEq, PartialOrd)]
enum Model {
    Capacity,
    Swipe,
    Edge,
    Geometry,
}
use Model::*;

fn decision(
    model: Model,
    x: usize,
    diff: usize,
    ordinary: &[Values],
    bonus: &[Values],
    r: i32,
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
            // These are two bounds on the same event. Do not add them.
            sum = sum.max(misses * ONE);
        }
        let bl = sum / (3 * windows as u64);
        output[j] = (ordinary_loss * (r - 1) as u64 + bl) / r as u64;
    }
    output
}

// The three card counts are drawn counts. A child either has a larger
// base or more cards drawn at the same base. A full deck adds eight units.
fn solve(model: Model, mut inspect: impl FnMut(usize, &[Values])) -> (u64, usize, i32, usize) {
    let mut t = vec![WON; RING * ROW];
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
                    for r in -20..=21 {
                        if r == 0 {
                            continue;
                        }
                        let value = if x >= 4096 {
                            WON
                        } else {
                            let mut ordinary = [WON; 12];
                            let mut i = 0;
                            for (drawn, stride) in [(a, 25), (b, 5), (c, 1)] {
                                if drawn < 4 {
                                    let v = child(&t, base, d + stride, reset(r));
                                    ordinary[i..i + 4 - drawn].fill(v);
                                    i += 4 - drawn;
                                }
                            }
                            let mut bonus = [WON; 8];
                            if r > 0 {
                                let next = if r == 1 { 21 } else { 1 - r };
                                for (i, entry) in bonus.iter_mut().enumerate() {
                                    *entry = child(&t, base + (2 << i), d, next);
                                }
                            }
                            decision(model, x, diff, &ordinary[..i], &bonus, r)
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
        inspect(base, &t);
    }
    worst
}
fn main() {
    for model in [Capacity, Swipe, Edge, Geometry] {
        let (loss, x, r, j) = solve(model, |_, _| {});
        println!(
            "{model:?} X={x} r={r} M={} loss >= {loss}/10^15 P(win) <= 0.{:015}",
            3 * MAXIMA[j],
            ONE - loss
        );
    }
}

#[cfg(test)]
mod check;
