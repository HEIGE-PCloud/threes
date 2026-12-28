use crate::agents::Agent;
use crate::game::{Block, Game, Start};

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
/// let result = play_episode::<RandomAgent>(123, 42, Start::Normal);
/// assert!(result.moves > 0);
/// ```
///
/// # Panics
///
/// Panics if the boost is invalid or the agent chooses a blocked swipe.
pub fn play_episode<A: Agent>(game_seed: u64, agent_seed: u64, start: Start) -> EpisodeResult {
    let mut game = Game::new(game_seed, start);
    let mut agent = A::new(agent_seed);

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
