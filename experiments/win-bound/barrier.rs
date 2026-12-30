//! A constructive limit on a family of relaxations. See barrier.md.
//! Use the project's actual swipe, spawn and terminal status implementations.
#![allow(dead_code)]
#[path = "../../src/game/block.rs"]
mod block;
#[path = "../../src/game/board.rs"]
mod board;
use block::Block;
use board::{Board, BoardStatus, Direction};

fn k(x: usize, d: usize) -> usize {
    x.count_ones() as usize + d
}

// Slots 0..d are majority smalls, followed by descending powers, then holes.
const LAYOUTS: [[usize; 16]; 3] = [
    [9, 7, 1, 10, 14, 5, 6, 8, 13, 4, 12, 11, 0, 15, 3, 2],
    [12, 5, 13, 1, 11, 14, 3, 7, 4, 8, 0, 2, 15, 9, 6, 10],
    [1, 11, 10, 2, 13, 14, 4, 3, 12, 8, 15, 9, 7, 5, 6, 0],
];

fn layout(x: usize, d: usize, order: [usize; 16]) -> Board {
    let mut sorted = order;
    sorted.sort_unstable();
    assert_eq!(sorted, std::array::from_fn(|i| i));
    let mut tiles = [None; 16];
    tiles[..d].fill(Some(Block::B1));
    let mut used = d;
    let mut block = Block::B6144;
    for bit in (0..12).rev() {
        if x & (1 << bit) != 0 {
            tiles[used] = Some(block);
            used += 1;
        }
        block = block.previous().unwrap();
    }
    assert_eq!(used, 14);
    Board::from(std::array::from_fn(|i| {
        std::array::from_fn(|j| tiles[order[4 * i + j]])
    }))
}

// At the first swipe of a visit, any bonus that leaves k < 14 is safe.
// Check all possible placements without knowing the candidate in advance.
fn bonus_exit(board: Board, x: usize, d: usize) -> bool {
    let mut tile = Block::B768;
    while tile >= Block::B6 {
        let y = x + tile.value() as usize / 3;
        if k(y, d) < 14 {
            for dir in Direction::ALL {
                let (moved, positions) = board.swipe_with_positions(dir);
                for pos in positions.into_iter().flatten() {
                    if moved.spawn(pos, tile).board_status() == BoardStatus::Lost {
                        return false;
                    }
                }
            }
        }
        tile = tile.previous().unwrap();
    }
    board.board_status() == BoardStatus::InProgress
}

// For each ordinary hint there must be one direction safe for every spawn.
// The same layout and all the effects of actual swipes persist until exit.
fn safe(board: Board, x: usize, d: usize) -> bool {
    if board.board_status() == BoardStatus::Lost {
        return false;
    }
    if x >= 4096 || k(x, d) < 14 {
        return true;
    }
    assert!((2..=4).contains(&d));
    assert_eq!(board.block_sum() as usize, 3 * x + d);
    assert_eq!(
        board.largest_block().unwrap().value() as usize,
        3 * (1 << x.ilog2())
    );
    for (tile, y, e) in [
        (Block::B1, x, d + 1),
        (Block::B2, x + 1, d - 1),
        (Block::B3, x + 1, d),
    ] {
        if e > 4 || k(y, e) >= 16 {
            continue; // impossible draw, or already charged as a loss
        }
        if !Direction::ALL.iter().any(|&dir| {
            let (moved, positions) = board.swipe_with_positions(dir);
            positions.iter().any(Option::is_some)
                && positions
                    .into_iter()
                    .flatten()
                    .all(|p| safe(moved.spawn(p, tile), y, e))
        }) {
            return false;
        }
    }
    true
}

fn verify_layouts() {
    let mut counts = [0; 3];
    for x in 1026..4096 {
        for d in 0..=4 {
            if k(x, d) != 14 {
                continue;
            }
            let i = LAYOUTS
                .iter()
                .position(|&order| {
                    let board = layout(x, d, order);
                    bonus_exit(board, x, d) && safe(board, x, d)
                })
                .expect("missing layout");
            if i == 1 {
                assert_eq!((x, d), (4093, 3));
            }
            if i == 2 {
                assert_eq!((x, d), (4091, 3));
            }
            counts[i] += 1;
        }
    }
    assert_eq!(counts, [76, 1, 1]);
    println!("Verified all 78 entry cases. Layout counts {counts:?}");
}

// Upper bound on loss of ONE policy in the relaxation. Round UP here.
const ONE: u64 = 1_000_000_000_000_000;
const INSIDE: usize = 3;
const BASES: usize = 129;
type Losses = [u64; 4];

fn index(base: usize, deck: usize, r: i32) -> usize {
    let slot = if r < 0 { 20 - r } else { r - 1 };
    (base / 2 % BASES * 124 + deck) * 41 + slot as usize
}

fn bound() -> (u64, u64) {
    // Modes 0,1,2 record the largest actual tile in units of three
    // (512,1024,2048). Mode 3 means a visit already in progress.
    let mut table = vec![[0; 4]; BASES * 124 * 41];
    let mut lowest = ONE;
    let mut highest = 0;
    for base in (1026..4096).step_by(2).rev() {
        for deck in (0..124).rev() {
            let [a, b, c] = [deck / 25, deck / 5 % 5, deck % 5];
            let x: usize = base + a.min(b) + c;
            let d = a.abs_diff(b);
            let cells = k(x, d);
            let n = (12 - a - b - c) as u64;
            let h = x.ilog2() as usize;
            for r in (-20_i32..=21).filter(|&r| r != 0) {
                let next = if r.abs() == 1 { 21 } else { r - r.signum() };
                let mut out: Losses = [0; 4];
                if x >= 4096 {
                    // Free win. No layout check is needed outside a visit.
                } else if cells >= 16 {
                    out.fill(ONE);
                } else {
                    let loss = |base: usize, deck: usize, r: i32, y: usize, e: usize| {
                        if y >= 4096 {
                            return 0;
                        }
                        let mode = if k(y, e) >= 14 && cells >= 14 {
                            INSIDE
                        } else {
                            h - 9
                        };
                        if k(y, e) >= 14 {
                            assert_eq!(y.ilog2() as usize, h);
                        }
                        table[index(base, deck, r)][mode]
                    };
                    let mut ordinary = 0;
                    for (used, step) in [(a, 25), (b, 5), (c, 1)] {
                        if used == 4 {
                            continue;
                        }
                        let (new_base, j) = if deck + step == 124 {
                            (base + 8, 0)
                        } else {
                            (base, deck + step)
                        };
                        let y = new_base + (j / 25).min(j / 5 % 5) + j % 5;
                        let e = (j / 25).abs_diff(j / 5 % 5);
                        ordinary += (4 - used) as u64 * loss(new_base, j, next, y, e);
                    }
                    let ordinary = ordinary.div_ceil(n);
                    for (mode, entry) in out.iter_mut().enumerate() {
                        let max_bit = if mode == INSIDE { h } else { mode + 9 };
                        if h < max_bit || h > max_bit + 1 || (mode == INSIDE && cells < 14) {
                            *entry = ONE; // unused states
                            continue;
                        }
                        if r < 0 {
                            *entry = ordinary;
                            continue;
                        }
                        let mut sum = 0;
                        let windows = max_bit - 5;
                        for w in 1..=windows {
                            for bit in w..=w + 2 {
                                let delta = 1 << bit;
                                let y = x + delta;
                                let abandon = mode == INSIDE || (cells >= 14 && k(y, d) >= 14);
                                sum += if abandon {
                                    ONE
                                } else {
                                    loss(base + delta, deck, if r == 1 { 21 } else { 1 - r }, y, d)
                                };
                            }
                        }
                        let bonus = sum.div_ceil(3 * windows as u64);
                        *entry = (ordinary * (r - 1) as u64 + bonus).div_ceil(r as u64);
                    }
                }
                table[index(base, deck, r)] = out;
                if deck == 0 && base <= 1544 {
                    // Valid opening region for the relaxation with M=3072.
                    lowest = lowest.min(out[1]);
                    highest = highest.max(out[1]);
                }
            }
        }
    }
    (lowest, highest)
}

fn main() {
    verify_layouts();
    let (lo, hi) = bound();
    println!("Loss upper bounds at entry range from {lo}/10^15 to {hi}/10^15");
    println!("Relaxed policy win probability >= 0.{:015}", ONE - hi);
    assert_eq!((lo, hi), (5_479_659_804_134, 5_697_963_299_367));
    assert!(hi < ONE / 100);
}
