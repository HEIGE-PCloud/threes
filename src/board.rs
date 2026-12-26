use crate::block::Block;

#[derive(Default, PartialEq, Debug)]
pub struct Board {
    board: [[Option<Block>; Board::COLS]; Board::ROWS],
}

impl From<[[Option<Block>; 4]; 4]> for Board {
    fn from(cells: [[Option<Block>; 4]; 4]) -> Self {
        Board { board: cells }
    }
}

impl Board {
    pub const ROWS: usize = 4;
    pub const COLS: usize = 4;

    pub fn iter(&self) -> impl Iterator<Item = &Option<Block>> {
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

macro_rules! cell {
    (_) => {
        None
    };
    (1) => {
        Some(Block::B1)
    };
    (2) => {
        Some(Block::B2)
    };
    (3) => {
        Some(Block::B3)
    };
    (6) => {
        Some(Block::B6)
    };
    (12) => {
        Some(Block::B12)
    };
    (24) => {
        Some(Block::B24)
    };
    (48) => {
        Some(Block::B48)
    };
    (96) => {
        Some(Block::B96)
    };
    (192) => {
        Some(Block::B192)
    };
    (384) => {
        Some(Block::B384)
    };
    (768) => {
        Some(Block::B768)
    };
    (1536) => {
        Some(Block::B1536)
    };
    (3072) => {
        Some(Block::B3072)
    };
    (6144) => {
        Some(Block::B6144)
    };
    (12288) => {
        Some(Block::B12288)
    };
    ($invalid:tt) => {
        compile_error!(concat!(stringify!($invalid), " is not a valaid block"))
    };
}

macro_rules! board {
    ($($($x:tt),+);+ $(;)?) => {
        Board::from([$([$(cell!($x)),+]),+])
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        use Block::*;
        let board = board![
            1, 2, _, _;
            3, 3, 6, _;
            _, _, _, _;
            _, _, _, _;
        ];
        let expected = Board::from([
            [Some(B1), Some(B2), None, None],
            [Some(B3), Some(B3), Some(B6), None],
            [None, None, None, None],
            [None, None, None, None],
        ]);
        assert_eq!(board, expected);
    }
}
