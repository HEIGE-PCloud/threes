use std::num::NonZeroUsize;

use rayon::prelude::*;
use threes::{
    Block, Direction, Game, Hint, Start,
    agents::{Agent, ExpectimaxAgent, ExpectimaxConfig, GreedyAgent, GreedyConfig, Heuristic},
    board,
    evaluation::{evaluate, evaluate_parallel},
};

#[test]
fn depth_one_matches_hinted_greedy_swipe_for_swipe() {
    for heuristic in [
        Heuristic::Score,
        Heuristic::EmptyCells,
        Heuristic::SnakeLinear,
        Heuristic::SnakeExponential,
        Heuristic::MergePotential,
        Heuristic::Balanced,
    ] {
        let mut greedy = GreedyAgent::new(
            0,
            &GreedyConfig {
                heuristic,
                use_hint: true,
                ..Default::default()
            },
        );
        let mut search = ExpectimaxAgent::new(
            0,
            &ExpectimaxConfig {
                heuristic,
                depth: NonZeroUsize::MIN,
                parallel_depth: 0,
                count_cards: true,
            },
        );
        let mut game = Game::new(20000, Start::Normal);
        loop {
            let expected = greedy.act(game.board(), game.hint());
            assert_eq!(
                search.act(game.board(), game.hint()),
                expected,
                "{heuristic:?} at move {}",
                game.moves()
            );
            if game.step(expected).0.is_terminal() {
                break;
            }
        }
    }
}

#[test]
fn depth_two_sees_a_merge_one_swipe_away() {
    let board = board![
        1, _, 2, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let hint = Hint::new(Block::B3);
    let mut config = ExpectimaxConfig {
        depth: NonZeroUsize::MIN,
        heuristic: Heuristic::Score,
        ..Default::default()
    };
    // All legal moves score 3. Only Left sets up a 1+2 merge next turn.
    assert_eq!(
        ExpectimaxAgent::new(0, &config).act(board, hint),
        Direction::Right
    );
    config.depth = NonZeroUsize::new(2).unwrap();
    assert_eq!(
        ExpectimaxAgent::new(0, &config).act(board, hint),
        Direction::Left
    );
}

#[test]
fn prefers_an_immediate_win_over_other_moves() {
    let board = board![
        6144, 6144, _, _;
           _,    _, _, _;
           _,    _, _, _;
           _,    _, _, _;
    ];
    for parallel_depth in [0, 2] {
        let config = ExpectimaxConfig {
            parallel_depth,
            ..Default::default()
        };
        let direction = ExpectimaxAgent::new(0, &config).act(board, Hint::new(Block::B24));
        assert!(board.swipe(direction).is_won());
    }
}

#[test]
fn splitting_search_preserves_counted_moves_across_turns() {
    let config = ExpectimaxConfig {
        count_cards: true,
        depth: NonZeroUsize::new(3).unwrap(),
        ..Default::default()
    };
    let mut serial = ExpectimaxAgent::new(0, &config);
    let mut parallel = ExpectimaxAgent::new(
        0,
        &ExpectimaxConfig {
            parallel_depth: 2,
            ..config
        },
    );
    let mut game = Game::new(42, Start::Normal);
    for _ in 0..8 {
        let (board, hint) = (game.board(), game.hint());
        let direction = serial.act(board, hint);
        assert_eq!(parallel.act(board, hint), direction);
        if game.step(direction).0.is_terminal() {
            break;
        }
    }
}

#[test]
fn depth_two_evaluation_is_reproducible_across_workers() {
    let seeds = [(42, 44), (43, 45)];
    let config = ExpectimaxConfig {
        count_cards: true,
        heuristic: Heuristic::Score,
        ..Default::default()
    };
    let serial: Vec<_> = evaluate::<ExpectimaxAgent>(seeds, Start::Normal, &config).collect();
    let parallel: Vec<_> =
        evaluate_parallel::<ExpectimaxAgent>(seeds, Start::Normal, &config).collect();
    assert_eq!(serial, parallel);
}
