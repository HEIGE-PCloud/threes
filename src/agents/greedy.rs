use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use super::Agent;
use crate::game::{Board, Direction, Hint};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum TieBreaking {
    /// Prefer right, then left, down and up.
    #[default]
    Deterministic,
    /// Choose uniformly among the highest-scoring legal swipes.
    Random,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::Args)]
pub struct GreedyConfig {
    /// How to choose between equally scoring moves.
    #[arg(long, value_enum, default_value_t = TieBreaking::default())]
    pub tie_breaking: TieBreaking,
}

/// Select the legal swipe with the highest immediate score.
pub struct GreedyAgent {
    rng: Option<StdRng>,
}

impl Agent for GreedyAgent {
    type Config = GreedyConfig;

    fn new(seed: u64, config: &Self::Config) -> Self {
        let rng = match config.tie_breaking {
            TieBreaking::Deterministic => None,
            TieBreaking::Random => Some(StdRng::seed_from_u64(seed)),
        };
        Self { rng }
    }

    fn act(&mut self, board: Board, _hint: Hint) -> Direction {
        // max_by_key keeps the last maximum, so the order resolves ties.
        let mut directions = Direction::ALL;
        if let Some(rng) = &mut self.rng {
            directions.shuffle(rng);
        }
        directions
            .into_iter()
            .map(|d| (d, board.swipe(d)))
            .filter(|(_, next)| *next != board)
            .max_by_key(|(_, next)| next.score())
            .expect("an in-progress board has at least one legal swipe")
            .0
    }
}
