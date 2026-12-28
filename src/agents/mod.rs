mod random;
mod greedy;

pub use random::RandomAgent;
pub use greedy::GreedyAgent;

use crate::game::{Board, Direction, Hint};

/// A player that sees the same board and hint as a human.
pub trait Agent {
    /// Create a fresh agent for an episode. Deterministic agents can ignore the seed.
    fn new(seed: u64) -> Self
    where
        Self: Sized;

    /// Choose a swipe that changes the board. Only called while the game is in progress.
    fn act(&mut self, board: Board, hint: Hint) -> Direction;
}
