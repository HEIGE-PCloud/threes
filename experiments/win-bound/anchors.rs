//! A policy in the game with persistent positions of every 1536, 3072 and 6144.
//! See anchors.md for the relaxation and the initial-deal argument.
#![allow(dead_code)]
#[path = "../../src/game/block.rs"]
mod block;
#[path = "../../src/game/board.rs"]
mod board;
use block::Block::{self, *};
use board::{Board, BoardStatus, Direction};

// Tracked positions start in the upper left. Each digit gives a tile in
// units of 1536, so T411 is [6144, 1536, 1536]. This is a policy choice.
// Other cells may contain smaller tiles.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Top {
    T2,
    T21,
    T211,
    T22,
    T4,
    T41,
    T411,
    T42,
    T421,
}
use Top::*;
const TOPS: [Top; 9] = [T2, T21, T211, T22, T4, T41, T411, T42, T421];
impl Top {
    fn tiles(self) -> &'static [Block] {
        match self {
            T2 => &[B3072],
            T21 => &[B3072, B1536],
            T211 => &[B3072, B1536, B1536],
            T22 => &[B3072, B3072],
            T4 => &[B6144],
            T41 => &[B6144, B1536],
            T411 => &[B6144, B1536, B1536],
            T42 => &[B6144, B3072],
            T421 => &[B6144, B3072, B1536],
        }
    }
    fn range(self) -> std::ops::RangeInclusive<usize> {
        match self {
            T2 => 1026..=1663,
            T21 => 1536..=2175,
            T211 => 2048..=2303,
            T22 => 2048..=2431,
            T4 => 2048..=2815,
            T41 => 2560..=3327,
            T411 => 3072..=3583,
            T42 => 3072..=3839,
            T421 => 3584..=4095,
        }
    }
    fn advance(self, x: usize) -> Self {
        match self {
            T2 if x >= 1536 => T21,
            T21 if x >= 2048 => T211,
            T211 => T22,
            T22 => T4,
            T4 if x >= 2560 => T41,
            T41 if x >= 3072 => T411,
            T411 => T42,
            T42 if x >= 3584 => T421,
            _ => self,
        }
    }
    fn units(self) -> usize {
        self.tiles().iter().map(|v| v.value() as usize / 3).sum()
    }
    fn holds(self, board: Board) -> bool {
        board
            .iter()
            .enumerate()
            .all(|(i, &v)| v.filter(|&b| b >= B1536) == self.tiles().get(i).copied())
    }
}
fn k(x: usize, d: usize) -> usize {
    x.count_ones() as usize + d
}

// At k=13 pick one layout BEFORE seeing the hint. Entries specify the
// indices of the tiles, with the fixed prefix put in place by swaps.
const ORDERS: [[usize; 16]; 8] = [
    [1, 2, 0, 9, 5, 7, 8, 15, 12, 10, 11, 6, 13, 3, 14, 4],
    [14, 13, 9, 4, 15, 6, 7, 8, 11, 5, 2, 10, 1, 3, 0, 12],
    [1, 10, 15, 2, 5, 9, 7, 14, 0, 8, 6, 13, 3, 11, 4, 12],
    [5, 11, 6, 3, 14, 8, 12, 10, 9, 13, 4, 7, 1, 15, 2, 0],
    [2, 11, 3, 7, 12, 6, 8, 10, 14, 9, 5, 4, 1, 0, 13, 15],
    [8, 12, 9, 15, 14, 7, 6, 5, 10, 3, 11, 4, 0, 2, 1, 13],
    [14, 5, 8, 13, 11, 3, 2, 7, 9, 4, 6, 10, 12, 1, 0, 15],
    [10, 7, 12, 11, 2, 15, 8, 1, 9, 0, 3, 13, 5, 6, 4, 14],
];

fn layout(x: usize, d: usize, top: Top, mut order: [usize; 16]) -> Board {
    let mut sorted = order;
    sorted.sort_unstable();
    assert_eq!(sorted, std::array::from_fn(|i| i));
    let make_pair = x - top.units() >= 512;
    let mut tiles = Vec::new();
    if !make_pair {
        tiles.resize(d, Some(B1));
    }
    let first = tiles.len();
    tiles.extend(top.tiles().iter().copied().map(Some));
    if make_pair {
        tiles.extend([Some(B768); 2]);
    }
    let fixed = tiles.len() - first;
    if make_pair {
        tiles.extend(vec![Some(B1); d]);
    }
    let mut t = B768;
    for bit in (0..9).rev() {
        if (x - top.units()) & (1 << bit) != 0 {
            tiles.push(Some(t));
        }
        t = t.previous().unwrap();
    }
    assert!(tiles.len() <= 16);
    tiles.resize(16, None);
    for i in 0..fixed {
        let pos = order.iter().position(|&v| v == i + first).unwrap();
        order.swap(i, pos);
    }
    let b = Board::from(std::array::from_fn(|i| {
        std::array::from_fn(|j| tiles[order[4 * i + j]])
    }));
    assert!(top.holds(b));
    assert_eq!(b.block_sum() as usize, 3 * x + d);
    b
}

// From first entry at 14, keep every tile and require safety against
// every spawn on each uncharged branch, including the exit swipe.
fn visit(board: Board, x: usize, d: usize, top: Top, first: bool) -> bool {
    if !top.holds(board) || board.board_status() == BoardStatus::Lost {
        return false;
    }
    if x >= 4096 || k(x, d) < 14 {
        return true;
    }
    assert_eq!(board.block_sum() as usize, 3 * x + d);
    let next = top.advance(x);
    assert!(d >= 2);
    let moves: Vec<_> = Direction::ALL
        .into_iter()
        .map(|dir| board.swipe_with_positions(dir))
        .filter(|(b, ps)| next.holds(*b) && ps.iter().any(Option::is_some))
        .collect();
    if first {
        // Charge bonuses that do not immediately exit. Use one direction
        // even across all bonus windows, before seeing the hidden candidate.
        if !moves.iter().any(|&(b, ps)| {
            ps.into_iter().flatten().all(|pos| {
                [B6, B12, B24, B48, B96, B192, B384, B768]
                    .into_iter()
                    .all(|t| {
                        let y = x + t.value() as usize / 3;
                        k(y, d) >= 14 || visit(b.spawn(pos, t), y, d, next, false)
                    })
            })
        }) {
            return false;
        }
    }
    for (tile, y, e) in [(B1, x, d + 1), (B2, x + 1, d - 1), (B3, x + 1, d)] {
        if e > 4 || k(y, e) >= 16 {
            continue;
        }
        if !moves.iter().any(|&(b, ps)| {
            ps.into_iter()
                .flatten()
                .all(|pos| visit(b.spawn(pos, tile), y, e, next, false))
        }) {
            return false;
        }
    }
    true
}

// Charge the printed 768 in this one formation. Its addition of 256
// units is also charged in the probability recurrence.
fn extra(top: Top, x: usize, d: usize, y: usize) -> bool {
    top == T42 && x == 3835 && d == 3 && y == 4091
}

fn can_enter(b: Board, x: usize, d: usize, top: Top) -> bool {
    let next = top.advance(x);
    let options: Vec<_> = Direction::ALL
        .into_iter()
        .map(|dir| b.swipe_with_positions(dir))
        .filter(|(moved, ps)| next.holds(*moved) && ps.iter().any(Option::is_some))
        .collect();
    let ok = |candidates: &[(Block, usize, usize)]| {
        options.iter().any(|&(moved, ps)| {
            ps.into_iter().flatten().all(|pos| {
                candidates.iter().all(|&(tile, y, e)| {
                    e > 4 || extra(top, x, d, y) || visit(moved.spawn(pos, tile), y, e, next, true)
                })
            })
        })
    };
    let powers: Vec<_> = [B6, B12, B24, B48, B96, B192, B384, B768]
        .into_iter()
        .filter(|t| t.value() <= top.tiles()[0].value() / 8)
        .map(|t| (t, x + t.value() as usize / 3, d))
        .collect();
    ok(&[(B1, x, d + 1)])
        && ok(&[(B2, x + 1, d - 1)])
        && ok(&[(B3, x + 1, d)])
        && powers.windows(3).all(ok)
}

// At most 12 required cells. Verify a movement that preserves the
// prescribed high tiles and leaves room for a live board after insertion.
fn easy(x: usize, d: usize, top: Top) -> bool {
    ORDERS.iter().any(|&order| {
        let board = layout(x, d, top, order);
        Direction::ALL.into_iter().any(|dir| {
            let (moved, positions) = board.swipe_with_positions(dir);
            top.advance(x).holds(moved)
                && positions.iter().any(Option::is_some)
                && moved.empty_positions().count() >= 2
        })
    })
}

// Fill the crossing board once, then play real moves to the target.
// The first two moves go up the third column. Its first three tiles
// are 1536, 768, 768. The next two go left along the top row.
fn finish(board: Board, step: usize) {
    if step == 4 {
        assert_eq!(board.board_status(), BoardStatus::Won);
        return;
    }
    assert_eq!(board.board_status(), BoardStatus::InProgress);
    let dir = if step < 2 {
        Direction::Up
    } else {
        Direction::Left
    };
    let (moved, positions) = board.swipe_with_positions(dir);
    assert!(positions.iter().any(Option::is_some));
    for p in positions.into_iter().flatten() {
        for tile in [B1, B2, B3, B6, B12, B24, B48, B96, B192, B384, B768] {
            finish(moved.spawn(p, tile), step + 1);
        }
    }
}

fn verify_finish() {
    for x in 4096..=4351 {
        for d in 0..=4 {
            if (x, d) == (4351, 4) {
                continue;
            }
            assert!(k(x, d) <= 13);
            let mut tiles = [None; 16];
            for (i, t) in [(0, B6144), (1, B3072), (2, B1536), (6, B768), (10, B768)] {
                tiles[i] = Some(t);
            }
            let mut free = tiles.iter_mut().filter(|t| t.is_none());
            for _ in 0..d {
                *free.next().unwrap() = Some(B1);
            }
            let mut tile = B384;
            for bit in (0..8).rev() {
                if x & (1 << bit) != 0 {
                    *free.next().unwrap() = Some(tile);
                }
                tile = tile.previous().unwrap();
            }
            let board = Board::from(std::array::from_fn(|i| {
                std::array::from_fn(|j| tiles[4 * i + j])
            }));
            assert_eq!(board.block_sum() as usize, 3 * x + d);
            assert!(T421.holds(board));
            finish(board, 0);
        }
    }
    println!("Verified the actual 12288 merge for all 1279 crossing cases");
}
fn verify() {
    let mut counts = [0; 8];
    for top in TOPS {
        for x in top.range() {
            for d in 0..=4 {
                let next = top.advance(x);
                let size = k(x, d);
                for delta in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256] {
                    if delta <= top.tiles()[0].value() as usize / 24 {
                        if x + delta < 4096 {
                            assert!(next.range().contains(&(x + delta)));
                        } else {
                            assert_eq!(next, T421);
                            assert!(x + delta <= 4351);
                        }
                    }
                }
                // A placed ordinary or bonus tile is always below 1536.
                if size < 13 && (x > top.units() || d > 0) {
                    assert!(easy(x, d, top), "no move for {x} {d} {top:?}");
                }
                if size == 13 {
                    let i = ORDERS
                        .iter()
                        .position(|&o| can_enter(layout(x, d, top, o), x, d, top))
                        .unwrap_or_else(|| panic!("no entry layout for {x} {d} {top:?}"));
                    counts[i] += 1;
                }
            }
        }
    }

    assert_eq!(counts, [327, 12, 4, 7, 9, 6, 23, 5]);
    println!(
        "Checked {} pre-entry cases with layout counts {counts:?}",
        counts.iter().sum::<usize>()
    );
}

// Upper bound on the probability charged to this specific policy.
// A mode encodes the top-row pattern and whether we were already at k>=14.
const SCALE: u64 = 1_000_000_000_000_000;
fn index(base: usize, prefix: usize, r: i32) -> usize {
    let slot = if r < 0 { 20 - r } else { r - 1 };
    ((base / 2) % 129 * 124 + prefix) * 41 + slot as usize
}

fn risk() -> (u64, u64) {
    let mut table = vec![[0u64; 18]; 129 * 124 * 41];
    let mut lo = SCALE;
    let mut hi = 0;
    for base in (1026..4096).step_by(2).rev() {
        for p in (0usize..124).rev() {
            let (a, b, c) = (p / 25, p / 5 % 5, p % 5);
            let x = base + a.min(b) + c;
            let d = a.abs_diff(b);
            let size = k(x, d);
            for r in (-20i32..=21).filter(|&r| r != 0) {
                let mut out = [SCALE; 18];
                if x < 4096 && size < 16 {
                    for top in TOPS {
                        if !top.range().contains(&x) {
                            continue;
                        }
                        let next = top.advance(x);
                        let value = |base, p, r, y, e| {
                            if y >= 4096 {
                                // Safe by verify_finish, including all four spawns.
                                assert_eq!(next, T421);
                                assert!(y <= 4351 && k(y, e) <= 13 && (y, e) != (4351, 4));
                                return 0;
                            }
                            assert!(next.range().contains(&y));
                            let later = size >= 14 && k(y, e) >= 14;
                            table[index(base, p, r)][2 * next as usize + later as usize]
                        };
                        let mut a_sum = 0;
                        for (used, step) in [(a, 25), (b, 5), (c, 1)] {
                            if used == 4 {
                                continue;
                            }
                            let (z, q) = if p + step == 124 {
                                (base + 8, 0)
                            } else {
                                (base, p + step)
                            };
                            let y = z + (q / 25).min(q / 5 % 5) + q % 5;
                            let e = (q / 25).abs_diff(q / 5 % 5);
                            let nr = if r.abs() == 1 { 21 } else { r - r.signum() };
                            a_sum += (4 - used) as u64 * value(z, q, nr, y, e);
                        }
                        let ordinary = a_sum.div_ceil((12 - a - b - c) as u64);
                        let i = 2 * top as usize;
                        if r < 0 {
                            out[i] = ordinary;
                            out[i + 1] = ordinary;
                            continue;
                        }
                        let windows = match top {
                            T2 | T21 | T211 | T22 => 5,
                            _ => 6,
                        };
                        let mut sum = 0;
                        for w in 1..=windows {
                            for bit in w..=w + 2 {
                                let delta = 1 << bit;
                                let y = x + delta;
                                sum += if extra(top, x, d, y) || (size >= 14 && k(y, d) >= 14) {
                                    SCALE
                                } else {
                                    value(base + delta, p, if r == 1 { 21 } else { 1 - r }, y, d)
                                };
                            }
                        }
                        let mix =
                            |bonus: u64| (ordinary * (r - 1) as u64 + bonus).div_ceil(r as u64);
                        out[i] = mix(sum.div_ceil(3 * windows));
                        out[i + 1] = mix(SCALE);
                    }
                }
                table[index(base, p, r)] = out;
                if p == 0 && base <= 1482 {
                    lo = lo.min(out[0]);
                    hi = hi.max(out[0]);
                }
            }
        }
    }
    (lo, hi)
}

fn main() {
    verify();
    verify_finish();
    let (lo, hi) = risk();
    println!("Loss upper bounds at entry range from {lo}/10^15 to {hi}/10^15");
    println!(
        "Position-preserving relaxed policy win probability >= 0.{:015}",
        SCALE - hi
    );

    assert_eq!((lo, hi), (5_480_445_619_986, 5_691_965_619_787));
    assert!(hi < SCALE / 100);
}
