mod random;

pub use random::RandomAgent;

use crate::game::{Board, Direction, Hint};

/// A player that sees the same board and hint as a human.
pub trait Agent {
    /// Choose a swipe that changes the board. Only called while the game is in progress.
    fn act(&mut self, board: Board, hint: Hint) -> Direction;
}
