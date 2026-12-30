//! One nibble per cell, low nibble first. Build the tables from the real
//! swipe routine so the simulator remains the sole authority on merges.
use super::*;
use std::sync::LazyLock;

const BLOCKS: [Block; 15] = {
    use Block::*;
    [
        B1, B2, B3, B6, B12, B24, B48, B96, B192, B384, B768, B1536, B3072, B6144, B12288,
    ]
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Packed(pub u64);

#[derive(Clone, Copy)]
pub(super) struct Swipe {
    pub board: Packed,
    // A bit in the low position of each eligible cell.
    pub spawns: u64,
}

struct Line {
    left: u16,
    right: u16,
    max: u8,
    score: i16,
}

pub(super) struct Tables(Vec<Line>);
pub(super) static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    Tables(
        (0..=u16::MAX)
            .map(|x| {
                let ranks = std::array::from_fn(|i| ((x >> (4 * i)) & 15) as i32);
                let mut cells = [[None; 4]; 4];
                cells[0] = ranks.map(|r| {
                    if r == 0 {
                        None
                    } else {
                        Some(BLOCKS[r as usize - 1])
                    }
                });
                let board = Board::from(cells);
                let moved = |d| Packed::from(board.swipe(d)).0 as u16;
                Line {
                    left: moved(Direction::Left),
                    right: moved(Direction::Right),
                    max: *ranks.iter().max().unwrap() as u8,
                    score: line_score(ranks),
                }
            })
            .collect(),
    )
});

// Halfrost's row features and coefficients (utils/utils.go). The equal-rank
// feature counts tiles in runs ignoring gaps, including 1s and 2s. The
// separate 1+2 feature only looks at physically adjacent cells.
fn line_score(ranks: [i32; 4]) -> i16 {
    let mut value = 10_000;
    let (mut last, mut run) = (0, 0);
    for r in ranks {
        if r == 0 {
            value += 500;
            continue;
        }
        value -= 100 * r;
        if r == last {
            value += if run == 1 { 400 } else { 200 };
            run += 1;
        } else {
            last = r;
            run = 1;
        }
    }
    let (mut up, mut down) = (0, 0);
    for pair in ranks.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if matches!((a, b), (1, 2) | (2, 1)) {
            value += 700;
        }
        let diff = a * a - b * b;
        up += diff.max(0);
        down += (-diff).max(0);
    }
    (value - 40 * up.min(down)).try_into().unwrap()
}

impl From<Board> for Packed {
    fn from(board: Board) -> Self {
        Self(board.iter().enumerate().fold(0, |x, (i, t)| {
            x | (t.map_or(0, |b| b as u64 + 1) << (4 * i))
        }))
    }
}

impl Packed {
    // Exchange the row/column index bits in two stages.
    #[inline]
    fn transpose(self) -> Self {
        let x = self.0;
        let a = (x ^ (x >> 12)) & 0x0000_f0f0_0000_f0f0;
        let x = x ^ a ^ (a << 12);
        let b = (x ^ (x >> 24)) & 0x0000_0000_ff00_ff00;
        Self(x ^ b ^ (b << 24))
    }

    #[inline]
    pub fn won(self) -> bool {
        let x = self.0 & (self.0 >> 1);
        x & (x >> 2) & 0x1111_1111_1111_1111 != 0
    }
}

impl Tables {
    #[inline]
    fn row(&self, b: Packed, i: usize) -> &Line {
        &self.0[(b.0 >> (16 * i)) as u16 as usize]
    }

    #[inline]
    pub fn largest(&self, b: Packed) -> Block {
        let rank = (0..4).map(|i| self.row(b, i).max).max().unwrap();
        BLOCKS[rank as usize - 1]
    }

    #[inline]
    pub fn swipes(&self, b: Packed) -> [Swipe; 4] {
        let t = b.transpose();
        let pair = |p: Packed| {
            let mut left = 0;
            let mut right = 0;
            for i in 0..4 {
                let row = self.row(p, i);
                left |= (row.left as u64) << (16 * i);
                right |= (row.right as u64) << (16 * i);
            }
            let changed = |q| {
                let x: u64 = p.0 ^ q;
                let x = x | (x >> 8);
                let x = x | (x >> 4);
                let x = x | (x >> 2);
                (x | (x >> 1)) & 0x0001_0001_0001_0001
            };
            [
                Swipe {
                    board: Packed(left),
                    spawns: changed(left) << 12,
                },
                Swipe {
                    board: Packed(right),
                    spawns: changed(right),
                },
            ]
        };
        let [up, down] = pair(t).map(|m| Swipe {
            board: m.board.transpose(),
            spawns: Packed(m.spawns).transpose().0,
        });
        let [left, right] = pair(b);
        [up, down, left, right]
    }

    #[inline]
    pub fn score(&self, b: Packed) -> f64 {
        let t = b.transpose();
        // A full board can be lost even at the probability/depth boundary.
        let occupied = b.0 | (b.0 >> 1);
        let full = (occupied | (occupied >> 2)) & 0x1111_1111_1111_1111 == 0x1111_1111_1111_1111;
        if full
            && (0..4).all(|i| {
                self.row(b, i).left == (b.0 >> (16 * i)) as u16
                    && self.row(t, i).left == (t.0 >> (16 * i)) as u16
            })
        {
            return 0.0;
        }
        let sum = |p| (0..4).map(|i| self.row(p, i).score as i32).sum::<i32>();
        (sum(b) + sum(t)) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_lines_match_swipes_and_spawn_masks() {
        for x in 0..=u16::MAX {
            let mut cells = [[None; 4]; 4];
            for (i, line) in cells.iter_mut().enumerate() {
                for j in 0..4 {
                    let r = ((x >> (4 * j)) & 15) as usize;
                    line[(i + j) % 4] = r.checked_sub(1).map(|k| BLOCKS[k]);
                }
            }
            // Include the entire line in row and column zero.
            for j in 0..4 {
                cells[j][0] = cells[0][j];
            }
            let b = Board::from(cells);
            let p = Packed::from(b);
            assert_eq!(p.won(), b.is_won());
            if let Some(max) = b.largest_block() {
                assert_eq!(TABLES.largest(p), max);
            }
            for (d, m) in Direction::ALL.into_iter().zip(TABLES.swipes(p)) {
                let (q, positions) = b.swipe_with_positions(d);
                let mask = positions
                    .into_iter()
                    .flatten()
                    .fold(0, |v, (r, c)| v | (1u64 << (4 * (4 * r + c))));
                assert_eq!((m.board, m.spawns), (Packed::from(q), mask), "{x:x} {d:?}");
            }
        }
    }

    #[test]
    fn matches_halfrost_score_table() {
        // GetHeurWeightScore at e049f3f, first row enumerated, others empty.
        // Weighting by index also catches permutations of the same scores.
        let mut total = 0;
        let mut weighted = 0;
        for line in 0..=u16::MAX {
            let score = TABLES.score(Packed(u64::from(line))) as i64;
            total += score;
            weighted += (i64::from(line) + 1) * score;
        }
        assert_eq!((total, weighted), (5_449_363_200, 177_162_105_190_720));
    }

    #[test]
    fn features_count_runs_gaps_and_adjacent_ones_and_twos() {
        assert_eq!(line_score([0; 4]), 12000);
        assert_eq!(line_score([1, 2, 1, 0]), 10000 + 500 + 1400 - 400 - 120);
        assert_eq!(line_score([3, 0, 3, 3]), 10000 + 500 + 600 - 900 - 360);
        assert_eq!(line_score([5, 4, 3, 2]), 8600);
    }
}
