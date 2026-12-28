use crate::block::Block;
use std::fmt;

pub type Cell = Option<Block>;

#[derive(Default, PartialEq)]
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

    pub fn contains(&self, block: Block) -> bool {
        self.iter().flatten().any(|b: &Block| b == &block)
    }

    pub fn board_result(self) -> BoardResult {
        if self.contains(Block::B12288) {
            return BoardResult::Win;
        }
        todo!()
    }

    pub fn swipe(mut self, direction: Direction) -> Self {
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
                }
            }
        }

        self
    }
}

#[derive(PartialEq)]
pub enum BoardResult {
    Win,
    Lose,
    InProgress,
}

impl BoardResult {
    pub fn in_progress(self: BoardResult) -> bool {
        self == BoardResult::InProgress
    }
}

pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}

impl Direction {
    pub fn dx(self) -> i32 {
        use Direction::*;
        match self {
            Up => 0,
            Down => 0,
            Left => -1,
            Right => 1,
        }
    }
    pub fn dy(self) -> i32 {
        use Direction::*;
        match self {
            Up => -1,
            Down => 1,
            Left => 0,
            Right => 0,
        }
    }
}
