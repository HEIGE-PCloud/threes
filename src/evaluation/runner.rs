use super::{EvaluationSummary, summarize};
use crate::agents::Agent;
use crate::game::{Block, Game, Start};
use rayon::prelude::*;
use std::num::NonZeroUsize;

/// The starting conditions and outcome of one complete game.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpisodeResult {
    pub game_seed: u64,
    pub agent_seed: u64,
    pub start: Start,
    pub score: u32,
    pub largest_block: Block,
    pub moves: usize,
}

/// Play one game with a fresh agent initialized from its own seed.
///
/// ```
/// use threes::{Start, agents::RandomAgent, evaluation::play_episode};
///
/// let result = play_episode::<RandomAgent>(123, 42, Start::Normal, &());
/// assert!(result.moves > 0);
/// ```
///
/// # Panics
///
/// Panics if the boost is invalid or the agent chooses a blocked swipe.
pub fn play_episode<A: Agent>(
    game_seed: u64,
    agent_seed: u64,
    start: Start,
    config: &A::Config,
) -> EpisodeResult {
    let mut game = Game::new(game_seed, start);
    let mut agent = A::new(agent_seed, config);

    loop {
        let direction = agent.act(game.board(), game.hint());
        let (status, moved) = game.step(direction);
        assert!(
            moved,
            "agent chose blocked swipe {direction:?} at move {} (game seed {game_seed}, agent seed {agent_seed}, start {start:?})",
            game.moves()
        );
        if status.is_terminal() {
            break;
        }
    }

    // Merges only increase block values, so the final maximum is the episode maximum.
    let board = game.board();
    EpisodeResult {
        game_seed,
        agent_seed,
        start,
        score: board.score(),
        largest_block: board.largest_block().expect("a finished game has blocks"),
        moves: game.moves(),
    }
}

/// Create a fresh agent per seed pair using the same configuration.
pub fn evaluate<A: Agent>(
    seeds: impl IntoIterator<Item = (u64, u64)>,
    start: Start,
    config: &A::Config,
) -> impl Iterator<Item = EpisodeResult> {
    seeds
        .into_iter()
        .map(move |(game_seed, agent_seed)| play_episode::<A>(game_seed, agent_seed, start, config))
}

/// Share the configuration across workers while keeping agent state local to each game.
pub fn evaluate_parallel<A: Agent>(
    seeds: impl IntoParallelIterator<Item = (u64, u64)>,
    start: Start,
    config: &A::Config,
) -> impl ParallelIterator<Item = EpisodeResult>
where
    A::Config: Sync,
{
    seeds
        .into_par_iter()
        .map(move |(game_seed, agent_seed)| play_episode::<A>(game_seed, agent_seed, start, config))
}

/// Evaluate consecutive game seeds in parallel, using the next range for agent seeds.
/// Both ranges wrap at u64::MAX, so every starting seed is valid.
pub fn evaluate_batch<A: Agent>(
    games: NonZeroUsize,
    seed: u64,
    start: Start,
    config: &A::Config,
) -> EvaluationSummary
where
    A::Config: Sync,
{
    let games = games.get();
    let seeds = (0..games).into_par_iter().map(|i| {
        let game_seed = seed.wrapping_add(i as u64);
        (game_seed, game_seed.wrapping_add(games as u64))
    });
    let results: Vec<_> = evaluate_parallel::<A>(seeds, start, config).collect();
    summarize(&results).expect("a nonzero number of games produces a summary")
}
