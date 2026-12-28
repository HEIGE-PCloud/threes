use rand::{SeedableRng, rngs::StdRng, seq::IteratorRandom};

use super::Agent;
use crate::game::{Board, Direction, Hint};

/// Chooses uniformly among legal swipes, independently of the game's RNG.
pub struct RandomAgent {
    rng: StdRng,
}

impl Agent for RandomAgent {
    type Config = ();

    fn new(seed: u64, _: &Self::Config) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }

    fn act(&mut self, board: Board, _hint: Hint) -> Direction {
        Direction::ALL
            .into_iter()
            .filter(|&direction| board.swipe(direction) != board)
            .choose(&mut self.rng)
            .expect("an in-progress board has at least one legal swipe")
    }
}
