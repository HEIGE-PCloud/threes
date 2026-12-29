use super::Block;
use std::fmt;

pub type Cell = Option<Block>;

/// A zero-based (row, column) pair.
pub type Position = (usize, usize);

/// One slot per row for horizontal swipes or per column for vertical swipes.
/// Unchanged lines have no spawn position.
pub type SpawnPositions = [Option<Position>; 4];

#[derive(Default, Clone, Copy, PartialEq)]
pub struct Board {
    board: [[Cell; Board::COLS]; Board::ROWS],
}

impl fmt::Debug for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in &self.board {
            write!(f, "\n[")?;
            for cell in row {
                match cell {
                    Some(block) => write!(f, "{:>6}", block.value())?,
                    None => write!(f, "{:>6}", "_")?,
                }
                write!(f, " ")?;
            }
            write!(f, "]")?;
        }
        Ok(())
    }
}

impl From<[[Cell; Board::COLS]; Board::ROWS]> for Board {
    fn from(cells: [[Cell; 4]; 4]) -> Self {
        Board { board: cells }
    }
}

impl Board {
    pub const ROWS: usize = 4;
    pub const COLS: usize = 4;

    pub fn iter(&self) -> impl Iterator<Item = &Cell> {
        self.board.iter().flatten()
    }

    /// Read a cell by its zero-based (row, column) position.
    pub fn cell(&self, (row, col): Position) -> Cell {
        self.board[row][col]
    }

    pub fn is_empty(&self, position: Position) -> bool {
        self.cell(position).is_none()
    }

    /// Yields unoccupied cells in row-major order.
    pub fn empty_positions(&self) -> impl Iterator<Item = Position> {
        self.iter()
            .enumerate()
            .filter_map(|(i, cell)| cell.is_none().then_some((i / Self::COLS, i % Self::COLS)))
    }

    /// Each horizontal or vertical pair once, including empty cells.
    /// Pairs run left to right and top to bottom, respectively.
    pub fn adjacent_pairs(&self) -> impl Iterator<Item = (Cell, Cell)> {
        Self::adjacent_positions().map(|(a, b)| (self.cell(a), self.cell(b)))
    }

    /// The same pairs by position, for callers that need to identify shared cells.
    pub(crate) fn adjacent_positions() -> impl Iterator<Item = (Position, Position)> {
        let horizontal = (0..Self::ROWS)
            .flat_map(|row| (0..Self::COLS - 1).map(move |col| ((row, col), (row, col + 1))));
        let vertical = (0..Self::COLS)
            .flat_map(|col| (0..Self::ROWS - 1).map(move |row| ((row, col), (row + 1, col))));
        horizontal.chain(vertical)
    }

    pub fn contains(&self, block: Block) -> bool {
        self.iter().flatten().any(|b: &Block| b == &block)
    }

    /// Sum of the printed values. Merges preserve it and each spawn increases it.
    pub fn block_sum(&self) -> i32 {
        self.iter().flatten().copied().map(Block::value).sum()
    }

    /// Sums the scores of all blocks currently on the board.
    pub fn score(&self) -> u32 {
        self.iter().flatten().copied().map(Block::score).sum()
    }

    /// Returns the highest block, or None for an empty board.
    pub fn largest_block(&self) -> Option<Block> {
        self.iter().flatten().copied().max_by_key(|b| b.value())
    }

    pub fn is_won(&self) -> bool {
        self.contains(Block::B12288)
    }

    pub fn board_status(&self) -> BoardStatus {
        if self.is_won() {
            return BoardStatus::Won;
        }
        for direction in Direction::ALL {
            let (_, positions) = self.swipe_with_positions(direction);
            if positions.iter().any(Option::is_some) {
                return BoardStatus::InProgress;
            }
        }
        return BoardStatus::Lost;
    }

    /// Moves and merges blocks without spawning a new block.
    pub fn swipe(self, direction: Direction) -> Self {
        self.swipe_with_positions(direction).0
    }

    /// Returns the shifted board and eligible positions on the opposite edge.
    /// The caller chooses where to spawn the incoming block.
    pub fn swipe_with_positions(mut self, direction: Direction) -> (Self, SpawnPositions) {
        use Direction::*;

        let all: &[usize] = &[0, 1, 2, 3];
        let forward: &[usize] = &[1, 2, 3];
        let backward: &[usize] = &[2, 1, 0];
        let (rows, cols, dr, dc) = match direction {
            Up => (forward, all, -1, 0),
            Down => (backward, all, 1, 0),
            Left => (all, forward, 0, -1),
            Right => (all, backward, 0, 1),
        };

        let mut positions = [None; 4];
        for &row in rows {
            for &col in cols {
                let Some(block) = self.board[row][col] else {
                    continue;
                };

                let next_row = row.strict_add_signed(dr);
                let next_col = col.strict_add_signed(dc);
                let next = match self.board[next_row][next_col] {
                    None => Some(block),
                    Some(destination) => block.merge(destination),
                };

                if let Some(next_block) = next {
                    self.board[next_row][next_col] = Some(next_block);
                    self.board[row][col] = None;

                    match direction {
                        Up => positions[col] = Some((Self::ROWS - 1, col)),
                        Down => positions[col] = Some((0, col)),
                        Left => positions[row] = Some((row, Self::COLS - 1)),
                        Right => positions[row] = Some((row, 0)),
                    }
                }
            }
        }

        (self, positions)
    }

    pub fn spawn(mut self, (row, col): Position, block: Block) -> Self {
        assert!(
            self.is_empty((row, col)),
            "Cannot spawn a block at occupied position ({row}, {col})"
        );

        self.board[row][col] = Some(block);
        self
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum BoardStatus {
    Won,
    Lost,
    InProgress,
}

impl BoardStatus {
    pub fn is_in_progress(self) -> bool {
        self == BoardStatus::InProgress
    }
    pub fn is_terminal(self) -> bool {
        !self.is_in_progress()
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}

impl Direction {
    pub const ALL: [Self; 4] = [Self::Up, Self::Down, Self::Left, Self::Right];
}
