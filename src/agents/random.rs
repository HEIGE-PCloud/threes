use rand::{SeedableRng, rngs::StdRng, seq::IteratorRandom};

use super::Agent;
use crate::game::{Board, Direction, Hint};

/// Chooses uniformly among legal swipes, independently of the game's RNG.
pub struct RandomAgent {
    rng: StdRng,
}

impl RandomAgent {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }
}

impl Agent for RandomAgent {
    fn act(&mut self, board: Board, _hint: Hint) -> Direction {
        Direction::ALL
            .into_iter()
            .filter(|&direction| board.swipe(direction) != board)
            .choose(&mut self.rng)
            .expect("an in-progress board has at least one legal swipe")
    }
}
