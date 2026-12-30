//! A policy in the game with persistent positions of every 3072 and 6144.
//! See anchors.md for the relaxation and the initial-deal argument.
#![allow(dead_code)]
#[path = "../../src/game/block.rs"]
mod block;
#[path = "../../src/game/board.rs"]
mod board;
use block::Block::{self, *};
use board::{Board, BoardStatus, Direction};

// The occupied cells of the top row, read from the upper left corner.
// This is a policy choice. The relaxed game itself permits any positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Top {
    One,
    Pair,
    Six,
    Both,
}
use Top::*;

impl Top {
    fn tiles(self) -> &'static [Block] {
        match self {
            One => &[B3072],
            Pair => &[B3072, B3072],
            Six => &[B6144],
            Both => &[B6144, B3072],
        }
    }
    fn units(self) -> usize {
        self.tiles().iter().map(|v| v.value() as usize / 3).sum()
    }
    fn holds(self, board: Board) -> bool {
        board
            .iter()
            .enumerate()
            .all(|(i, &v)| v.filter(|&b| b >= B3072) == self.tiles().get(i).copied())
    }
    // All states reached by the policy satisfy these inclusive limits.
    fn range(self) -> std::ops::RangeInclusive<usize> {
        match self {
            One => 1026..=2175,
            Pair => 2048..=2303,
            Six => 2048..=3327,
            Both => 3072..=4095,
        }
    }
    fn advance(self, x: usize) -> Self {
        match self {
            One if x >= 2048 => Pair,
            Pair => Six,
            Six if x >= 3072 => Both,
            _ => self,
        }
    }
}

fn k(x: usize, d: usize) -> usize {
    x.count_ones() as usize + d
}

// At k=13 pick one layout BEFORE seeing the hint. Entries specify the
// indices of the tiles, with the fixed prefix put in place by swaps.
const ORDERS: [[usize; 16]; 6] = [
    [1, 2, 0, 9, 5, 7, 8, 15, 12, 10, 11, 6, 13, 3, 14, 4],
    [14, 13, 9, 4, 15, 6, 7, 8, 11, 5, 2, 10, 1, 3, 0, 12],
    [1, 10, 15, 2, 5, 9, 7, 14, 0, 8, 6, 13, 3, 11, 4, 12],
    [5, 11, 6, 3, 14, 8, 12, 10, 9, 13, 4, 7, 1, 15, 2, 0],
    [2, 11, 3, 7, 12, 6, 8, 10, 14, 9, 5, 4, 1, 0, 13, 15],
    [8, 12, 9, 15, 14, 7, 6, 5, 10, 3, 11, 4, 0, 2, 1, 13],
];

fn layout(x: usize, d: usize, top: Top, mut order: [usize; 16]) -> Board {
    let mut sorted = order;
    sorted.sort_unstable();
    assert_eq!(sorted, std::array::from_fn(|i| i));
    let make_pair = x - top.units() >= 1024;
    let mut tiles = Vec::new();
    if !make_pair {
        tiles.resize(d, Some(B1));
    }
    let first = tiles.len();
    tiles.extend(top.tiles().iter().copied().map(Some));
    if make_pair {
        tiles.extend([Some(B1536); 2]);
    }
    let fixed = tiles.len() - first;
    if make_pair {
        tiles.extend(vec![Some(B1); d]);
    }
    let mut t = B1536;
    for bit in (0..10).rev() {
        if (x - top.units()) & (1 << bit) != 0 {
            tiles.push(Some(t));
        }
        t = t.previous().unwrap();
    }
    assert!(tiles.len() <= 15 + usize::from(x >= 4096));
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
    assert_eq!(top.advance(x), top);
    assert!(d >= 2);
    let moves: Vec<_> = Direction::ALL
        .into_iter()
        .map(|dir| board.swipe_with_positions(dir))
        .filter(|(b, ps)| top.holds(*b) && ps.iter().any(Option::is_some))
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
                        k(y, d) >= 14 || visit(b.spawn(pos, t), y, d, top, false)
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
                .all(|pos| visit(b.spawn(pos, tile), y, e, top, false))
        }) {
            return false;
        }
    }
    true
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
                candidates
                    .iter()
                    .all(|&(tile, y, e)| e > 4 || visit(moved.spawn(pos, tile), y, e, next, true))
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

// The first crossing has X=4096..4351 and the two large tiles still
// in place. Reconfigure the smaller part once and use three actual
// swipes. Quantify over a superset of all legal incoming sequences.
fn finish(board: Board, left: usize) {
    if left == 0 {
        assert_eq!(board.board_status(), BoardStatus::Won);
        return;
    }
    assert_eq!(board.board_status(), BoardStatus::InProgress);
    let (moved, positions) = board.swipe_with_positions(Direction::Left);
    assert!(positions.iter().any(Option::is_some));
    for pos in positions.into_iter().flatten() {
        for tile in [B1, B2, B3, B6, B12, B24, B48, B96, B192, B384, B768] {
            finish(moved.spawn(pos, tile), left - 1);
        }
    }
}

fn verify_finish() {
    for x in 4096..=4351 {
        for d in 0..=4 {
            assert!(k(x, d) <= 13);
            let b = layout(x, d, Both, std::array::from_fn(|i| i));
            finish(b, 3);
        }
    }
    println!("Verified the actual 12288 merge for all 1280 crossing cases");
}

fn verify() {
    let mut counts = [0; 6];
    for top in [One, Pair, Six, Both] {
        for x in top.range() {
            for d in 0..=4 {
                let next = top.advance(x);
                let size = k(x, d);
                for delta in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256] {
                    if delta <= top.tiles()[0].value() as usize / 24 {
                        if x + delta < 4096 {
                            assert!(next.range().contains(&(x + delta)));
                        } else {
                            assert_eq!(next, Both);
                            assert!(x + delta <= 4351);
                        }
                    }
                }
                // A placed ordinary or bonus tile is always below 3072.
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
    assert_eq!(counts, [268, 12, 8, 7, 2, 1]);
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
    let mut table = vec![[0u64; 8]; 129 * 124 * 41];
    let mut lo = SCALE;
    let mut hi = 0;
    for base in (1026..4096).step_by(2).rev() {
        for p in (0usize..124).rev() {
            let (a, b, c) = (p / 25, p / 5 % 5, p % 5);
            let x = base + a.min(b) + c;
            let d = a.abs_diff(b);
            let size = k(x, d);
            for r in (-20i32..=21).filter(|&r| r != 0) {
                let mut out = [SCALE; 8];
                if x < 4096 && size < 16 {
                    for top in [One, Pair, Six, Both] {
                        if !top.range().contains(&x) {
                            continue;
                        }
                        let next = top.advance(x);
                        let value = |base, p, r, y, e| {
                            if y >= 4096 {
                                // Safe by verify_finish, including all three spawns.
                                assert_eq!(next, Both);
                                assert!(y <= 4351 && k(y, e) <= 13);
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
                            One | Pair => 5,
                            Six | Both => 6,
                        };
                        let mut sum = 0;
                        for w in 1..=windows {
                            for bit in w..=w + 2 {
                                let delta = 1 << bit;
                                let y = x + delta;
                                sum += if size >= 14 && k(y, d) >= 14 {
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
                if p == 0 && base <= 1544 {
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
    assert_eq!((lo, hi), (5_479_661_059_327, 5_697_960_147_437));
    assert!(hi < SCALE / 100);
}
