use std::fmt;
use crate::block::Block;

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

impl From<[[Cell; 4]; 4]> for Board {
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
    pub fn swipe(self: Board) -> Board {
        todo!()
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


#[cfg(test)]
mod tests {
    use crate::board;

    #[test]
    fn debug_print() {
        let board = board![
          1, 2, 3, 6;
          12, 24, 48, 96;
          192, 384, 768, 1536;
          3072, 6144, 12288, _;
        ];
        let actual = format!("{board:?}");
        let expected = "
[     1      2      3      6 ]
[    12     24     48     96 ]
[   192    384    768   1536 ]
[  3072   6144  12288      _ ]";
        
        assert_eq!(actual, expected);
    }
}
