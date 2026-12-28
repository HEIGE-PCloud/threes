use rayon::iter::ParallelIterator;
use threes::{
    Block, Board, Corner, Direction, Game, Hint, Start,
    agents::{Agent, RandomAgent},
    evaluation::{evaluate, evaluate_parallel, play_episode},
};

#[test]
fn recorded_inputs_reproduce_the_episode() {
    let result = play_episode::<RandomAgent>(123, 42, Start::Normal);
    let replay = play_episode::<RandomAgent>(result.game_seed, result.agent_seed, result.start);

    assert_eq!(replay, result);
}

#[test]
fn episode_matches_a_manually_played_boosted_game() {
    let start = Start::Boost {
        block: Block::B192,
        corner: Corner::BottomRight,
    };
    let result = play_episode::<RandomAgent>(123, 42, start);
    let mut game = Game::new(123, start);
    let mut agent = RandomAgent::new(42);
    let mut moves = 0;
    while game.board().board_status().is_in_progress() {
        let direction = agent.act(game.board(), game.hint());
        assert!(game.step(direction).1);
        moves += 1;
    }

    assert_eq!(result.start, start);
    assert_eq!(result.moves, moves);
    assert_eq!(result.score, game.board().score());
    assert!(game.board().contains(result.largest_block));
    assert!(
        game.board()
            .iter()
            .flatten()
            .all(|&b| b <= result.largest_block)
    );
}

#[test]
fn empty_board_has_no_largest_block() {
    assert_eq!(Board::default().largest_block(), None);
}

#[test]
#[should_panic(expected = "agent chose blocked swipe")]
fn blocked_swipes_fail_instead_of_looping_forever() {
    struct AlwaysUp;

    impl Agent for AlwaysUp {
        fn new(_: u64) -> Self {
            Self
        }

        fn act(&mut self, _: Board, _: Hint) -> Direction {
            Direction::Up
        }
    }

    play_episode::<AlwaysUp>(123, 42, Start::Normal);
}

#[test]
fn parallel_evaluate_eq_sequential_evaluate() {
    let seeds: Vec<_> = (0..100).map(|i| (i, i + 100)).collect();

    let sequential: Vec<_> = evaluate::<RandomAgent>(seeds.clone(), Start::Normal).collect();

    let parallel: Vec<_> = evaluate_parallel::<RandomAgent>(seeds, Start::Normal).collect();

    assert_eq!(sequential, parallel);
}
