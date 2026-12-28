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
    pub fn swipe(self: Board, direction: Direction) -> Board {
        use Direction::*;
        let xs: &[usize] = match direction {
            Up => &[1, 2, 3],
            Down => &[2, 1, 0],
            Left | Right => &[0, 1, 2, 3],
        };
        let ys: &[usize] = match direction {
            Up | Down => &[0,1,2,3],
            Left => &[1,2,3],
            Right => &[2,1,0],
        };
        let dx: isize = match direction {
            Up => -1,
            Down => 1,
            Left | Right => 0,
        };
        let dy: isize = match direction {
            Up | Down => 0,
            Left => -1,
            Right => 1,
        };
        let mut result = self;
        for &x in xs {
            for &y in ys {
                if let Some(current_block) = result.board[x][y] {
                    let nx = x.strict_add_signed(dx);
                    let ny = y.strict_add_signed(dy);
                    if let Some(new_block) = result.board[nx][ny] {
                        if let Some(merged_block) = current_block.merge(new_block) {
                            result.board[nx][ny] = Some(merged_block);
                            result.board[x][y] = None;
                        }
                    } else {
                        result.board[nx][ny] = result.board[x][y];
                        result.board[x][y] = None;
                    }
                }
            }
        }

        return result;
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
