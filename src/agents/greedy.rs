use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use super::Agent;
use crate::game::{Block, Board, Cell, Direction, Hint, SpawnPositions};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum TieBreaking {
    /// Prefer right, then left, down and up.
    #[default]
    Deterministic,
    /// Choose uniformly among the best legal swipes.
    Random,
}

/// Rank a board, either before or after the hinted block spawns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Heuristic {
    /// Maximize the board's immediate score.
    #[default]
    Score,
    /// Maximize free cells, giving each merge equal weight.
    EmptyCells,
    /// Weight block values from 15 to 0 along a snake starting at the top left.
    SnakeLinear,
    /// Halve the weight at each step along the same snake.
    SnakeExponential,
    /// Reward empty cells and distinct blocks with an adjacent merge partner.
    MergePotential,
    /// Combine merge opportunities, space, rank gradients and corner placement.
    Balanced,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::Args)]
pub struct GreedyConfig {
    /// How to rank boards after a swipe.
    #[arg(long, value_enum, default_value_t = Heuristic::default())]
    pub heuristic: Heuristic,

    /// How to choose between equally ranked moves.
    #[arg(long, value_enum, default_value_t = TieBreaking::default())]
    pub tie_breaking: TieBreaking,

    /// Evaluate possible spawns using the visible hint, prioritizing survival.
    #[arg(long)]
    pub use_hint: bool,
}

/// Rank legal swipes by the chosen heuristic, optionally accounting for the spawn.
pub struct GreedyAgent {
    config: GreedyConfig,
    rng: Option<StdRng>,
}

impl Agent for GreedyAgent {
    type Config = GreedyConfig;

    fn new(seed: u64, config: &Self::Config) -> Self {
        let rng = match config.tie_breaking {
            TieBreaking::Deterministic => None,
            TieBreaking::Random => Some(StdRng::seed_from_u64(seed)),
        };
        Self {
            config: *config,
            rng,
        }
    }

    fn act(&mut self, board: Board, hint: Hint) -> Direction {
        // max_by_key keeps the last maximum, so the order resolves ties.
        let mut directions = Direction::ALL;
        if let Some(rng) = &mut self.rng {
            directions.shuffle(rng);
        }
        directions
            .into_iter()
            .filter_map(|direction| {
                let (after, positions) = board.swipe_with_positions(direction);
                if after == board {
                    return None;
                }
                let value = if self.config.use_hint {
                    self.expected_value(after, positions, hint)
                } else {
                    (0, self.config.heuristic.evaluate(&after))
                };
                Some((direction, value))
            })
            .max_by_key(|&(_, value)| value)
            .expect("an in-progress board has at least one legal swipe")
            .0
    }
}

impl GreedyAgent {
    /// Compare immediate survival probability first, then mean heuristic value.
    /// Only the current swipe and its spawn are simulated.
    fn expected_value(&self, after: Board, positions: SpawnPositions, hint: Hint) -> (i64, i64) {
        if after.is_won() {
            return (i64::MAX, 0);
        }

        let fills_board = after.empty_positions().count() == 1;
        let mut safe = 0;
        let mut total = 0;
        let mut outcomes = 0;
        for position in positions.into_iter().flatten() {
            for block in hint.candidates() {
                let next = after.spawn(position, block);
                // A full board needs at least one adjacent merge to stay playable.
                if !fills_board || next.adjacent_pairs().any(|(a, b)| compatible(a, b)) {
                    safe += 1;
                }
                total += self.config.heuristic.evaluate(&next);
                outcomes += 1;
            }
        }

        // Each position and card are uniform and independent. A common denominator
        // of 72 is divisible by every product of 1..=4 positions and 1..=3 cards.
        let scale = 72 / outcomes;
        (safe * scale, total * scale)
    }
}

/// Reuse the exact features behind the warm-start policy. Keep these in
/// checkpoint order, with roughly comparable magnitudes for the network.
pub(super) fn layout(board: &Board) -> [f32; 13] {
    let f = Features::extract(board);
    [
        f.balanced() as f32 / 1000.0,
        f.empty as f32 / 4.0,
        f.pairs as f32 / 4.0,
        (2 * f.pairs - f.paired_tiles) as f32 / 2.0,
        f.pair_rank as f32 / 8.0,
        f.unmatched_rank as f32 / 40.0,
        f.same_low as f32 / 2.0,
        f.gap_pairs as f32 / 2.0,
        f.blocked_pairs as f32 / 2.0,
        f.diagonal_pairs as f32 / 4.0,
        f.roughness as f32 / 700.0,
        f.exposed_rank as f32 / 30.0,
        f.inversions as f32 / 500.0,
    ]
}

impl Heuristic {
    pub fn evaluate(&self, board: &Board) -> i64 {
        match self {
            Self::Score => i64::from(board.score()),
            Self::EmptyCells => board.empty_positions().count() as i64,
            Self::SnakeLinear => snake_score(board, i64::from),
            Self::SnakeExponential => snake_score(board, |rank| 1_i64 << rank),
            Self::MergePotential => Features::extract(board).merge_potential(),
            Self::Balanced => Features::extract(board).balanced(),
        }
    }
}

fn snake_score(board: &Board, weight: impl Fn(u32) -> i64) -> i64 {
    // Board::iter visits cells in row order. Reverse every other row's ranks.
    const RANKS: [[u32; Board::COLS]; Board::ROWS] =
        [[15, 14, 13, 12], [8, 9, 10, 11], [7, 6, 5, 4], [0, 1, 2, 3]];

    board
        .iter()
        .zip(RANKS.iter().flatten())
        .map(|(cell, &rank)| cell.map_or(0, |block| i64::from(block.value()) * weight(rank)))
        .sum()
}

// Treat 1 and 2 as the same size for layout, but use the actual merge rules
// for compatibility. Empty = 0, 1 or 2 = 1, 3 = 2, 6 = 3, 12 = 4, ...
const fn rank(cell: Cell) -> i64 {
    match cell {
        None => 0,
        Some(Block::B1) => 1,
        Some(block) => block as i64,
    }
}

// An edge is ordered from the cell nearer the top-left corner to the farther
// one. Its contribution depends only on those two cells, even across boards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Edge {
    compatible: bool,
    inversions: i64,
    exposed_rank: i64,
    roughness: i64,
}

impl Edge {
    const fn new(a: Cell, b: Cell) -> Self {
        let near = rank(a);
        let far = rank(b);
        let gap = (near - far).abs();
        let exposed = near == 0 || far == 0;
        Self {
            compatible: matches!((a, b), (Some(a), Some(b)) if a.merge(b).is_some()),
            inversions: if far > near {
                far.pow(3) - near.pow(3) - 3 * gap.pow(2)
            } else {
                0
            },
            exposed_rank: if exposed { gap } else { 0 },
            roughness: if exposed { 0 } else { gap * (23 - gap) },
        }
    }
}

// Precompute all 16 × 16 pairs once at compile time. Empty cells use the
// last index, leaving the distinct block discriminants intact (including 1 and 2).
fn edge(a: Cell, b: Cell) -> Edge {
    const EMPTY: usize = Block::B12288 as usize + 1;
    const N: usize = EMPTY + 1;
    static TABLE: [[Edge; N]; N] = {
        let mut cells = [None; N];
        let mut current = Some(Block::B12288);
        while let Some(block) = current {
            cells[block as usize] = Some(block);
            current = block.previous();
        }

        let mut table = [[Edge::new(None, None); N]; N];
        let mut i = 0;
        while i < N {
            let mut j = 0;
            while j < N {
                table[i][j] = Edge::new(cells[i], cells[j]);
                j += 1;
            }
            i += 1;
        }
        table
    };
    let index = |cell: Cell| cell.map_or(EMPTY, |block| block as usize);
    TABLE[index(a)][index(b)]
}

fn compatible(a: Cell, b: Cell) -> bool {
    edge(a, b).compatible
}

#[derive(Default)]
struct Features {
    empty: i64,
    pairs: i64,
    paired_tiles: i64,
    pair_rank: i64,
    unmatched_rank: i64,
    same_low: i64,
    gap_pairs: i64,
    blocked_pairs: i64,
    diagonal_pairs: i64,
    roughness: i64,
    exposed_rank: i64,
    inversions: i64,
    placement: i64,
}

impl Features {
    fn extract(board: &Board) -> Self {
        let mut features = Self::default();
        let mut paired = [[false; Board::COLS]; Board::ROWS];

        for (first, second) in Board::adjacent_positions() {
            let a = board.cell(first);
            let b = board.cell(second);
            let pair = edge(a, b);
            if pair.compatible {
                paired[first.0][first.1] = true;
                paired[second.0][second.1] = true;
                features.pairs += 1;
                features.pair_rank += rank(a) - 1;
            } else if rank(a) == 1 && a == b {
                features.same_low += 1;
            }
            features.inversions += pair.inversions;
            features.exposed_rank += pair.exposed_rank;
            features.roughness += pair.roughness;
        }

        for (row, line) in paired.iter().enumerate() {
            for (col, &has_partner) in line.iter().enumerate() {
                let a = board.cell((row, col));
                let size = rank(a);
                if a.is_none() {
                    features.empty += 1;
                } else if has_partner {
                    features.paired_tiles += 1;
                } else {
                    features.unmatched_rank += size;
                }

                // Favor large blocks near the top left, particularly the corner itself.
                let proximity = (Board::ROWS + Board::COLS - 2 - row - col) as i64;
                let corner = if (row, col) == (0, 0) { 6 } else { 0 };
                features.placement += size.pow(2) * (proximity + corner - size);

                // Pairs two cells apart may have an empty gap or a blocker.
                for (dr, dc) in [(0, 1), (1, 0)] {
                    let end = (row + 2 * dr, col + 2 * dc);
                    if end.0 < Board::ROWS && end.1 < Board::COLS && compatible(a, board.cell(end))
                    {
                        if board.is_empty((row + dr, col + dc)) {
                            features.gap_pairs += 1;
                        } else {
                            features.blocked_pairs += 1;
                        }
                    }
                }

                // Count both diagonals of each 2x2 square.
                if row + 1 < Board::ROWS && col + 1 < Board::COLS {
                    features.diagonal_pairs +=
                        i64::from(compatible(a, board.cell((row + 1, col + 1))));
                    features.diagonal_pairs += i64::from(compatible(
                        board.cell((row, col + 1)),
                        board.cell((row + 1, col)),
                    ));
                }
            }
        }
        features
    }

    /// Each empty cell gives as much space as completing one disjoint merge.
    fn merge_potential(&self) -> i64 {
        2 * self.empty + self.paired_tiles
    }

    /// Integer weights tuned for mean final score on normal-start development
    /// games with the visible hint. No future swipe or hidden deck is consulted.
    fn balanced(&self) -> i64 {
        // In [3, 3, 3] the middle tile cannot participate in both merges.
        let overlap = 2 * self.pairs - self.paired_tiles;
        let space = 196 * self.empty - 2 * self.empty.pow(2);
        let merges = 164 * self.pairs
            - 129 * overlap
            - 11 * self.pair_rank
            - 15 * self.unmatched_rank
            - 39 * self.same_low;
        let setups = 106 * self.gap_pairs - 12 * self.blocked_pairs + 50 * self.diagonal_pairs;
        let layout = self.placement - self.inversions - self.roughness - 8 * self.exposed_rank;
        space + merges + setups + layout
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board;

    #[test]
    fn lookup_matches_direct_scoring_for_every_ordered_pair() {
        use Block::*;
        let cells = [
            B1, B2, B3, B6, B12, B24, B48, B96, B192, B384, B768, B1536, B3072, B6144, B12288,
        ]
        .into_iter()
        .map(Some)
        .chain([None]);
        for a in cells.clone() {
            for b in cells.clone() {
                assert_eq!(edge(a, b), Edge::new(a, b), "{a:?} and {b:?}");
            }
        }
    }

    #[test]
    fn expected_value_averages_every_eligible_edge_and_bonus_card() {
        let agent = GreedyAgent::new(
            0,
            &GreedyConfig {
                heuristic: Heuristic::SnakeLinear,
                use_hint: true,
                ..Default::default()
            },
        );
        let board = board![
            _, 96, _, _;
            _,  6, _, _;
            _,  3, _, _;
            _,  1, _, _;
        ];
        let (after, positions) = board.swipe_with_positions(Direction::Left);
        let base = Heuristic::SnakeLinear.evaluate(&after);
        // 4 positions with weights 12, 11, 4, 3 and two equally likely cards, 12 and 6.
        // Mean contribution is 7.5 * 9 = 67.5. Preserve the fraction when ranking.
        assert_eq!(
            agent.expected_value(after, positions, Hint::new(Block::B12)),
            (72, 72 * base + 4860)
        );
    }
}
