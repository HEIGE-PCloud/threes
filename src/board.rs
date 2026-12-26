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

#[cfg(test)]
mod tests {
    // use super::*;

    use crate::Board;

    #[test]
    fn it_works() {
        let board = Board::from([
            [None, None, None, None],
            [None, None, None, None],
            [None, None, None, None],
            [None, None, None, None],
        ]);
        let expected_board = Board::from([
            [None, None, None, None],
            [None, None, None, None],
            [None, None, None, None],
            [None, None, None, None],
        ]);
        assert_eq!(board, expected_board);
    }
}
