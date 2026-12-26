use crate::block::Block;

pub struct Board {
    board: [[Option<Block>; 4]; 4],
}

impl Board {
    pub fn contains(self, block: Block) -> bool {
        for row in self.board {
            for option_b in row {
                match option_b {
                    Some(b) => {
                        if (b == block) {
                            return true;
                        }
                    }
                    _ => continue,
                };
            }
        }
        return false;
    }
    pub fn board_result(self) -> BoardResult {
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

pub fn add(left: u64, right: u64) -> u64 {
    left + right
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}
