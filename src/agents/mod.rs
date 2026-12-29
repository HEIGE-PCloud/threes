mod card_counter;
mod expectimax;
mod greedy;
mod random;

pub use card_counter::{CardCounter, HintProbability};
pub use expectimax::{ExpectimaxAgent, ExpectimaxConfig};
pub use greedy::{GreedyAgent, GreedyConfig, Heuristic, TieBreaking};
pub use random::RandomAgent;

use crate::game::{Board, Direction, Hint};

/// Root search events, emitted on the calling thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchProgress {
    Started { depth: usize, limit: usize },
    Completed { depth: usize },
}

/// A player that sees the same board and hint as a human.
pub trait Agent {
    /// Settings shared by every episode of an experiment.
    type Config;

    /// Create a fresh agent for an episode. Deterministic agents can ignore the seed.
    fn new(seed: u64, config: &Self::Config) -> Self
    where
        Self: Sized;

    /// Choose a swipe that changes the board. Only called while the game is in progress.
    fn act(&mut self, board: Board, hint: Hint) -> Direction;

    /// Agents without a search tree can choose a move without reporting depths.
    fn act_with_progress(
        &mut self,
        board: Board,
        hint: Hint,
        _report: &mut dyn FnMut(SearchProgress),
    ) -> Direction {
        self.act(board, hint)
    }
}
