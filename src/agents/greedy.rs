use crate::Direction;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use crate::{Board, Hint, agents::Agent};

pub struct GreedyAgent {
    rng: StdRng,
}

impl Agent for GreedyAgent {
    fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }

    fn act(&mut self, board: Board, _hint: Hint) -> Direction {
        let mut directions = Direction::ALL;
        directions.shuffle(&mut self.rng);
        directions
            .into_iter()
            .map(|d| (d, board.swipe(d)))
            .filter(|(_, next)| *next != board)
            .max_by_key(|(_, next)| next.score())
            .expect("an in-progress board has at least one legal swipe")
            .0
    }
}
