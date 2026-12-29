use std::num::NonZeroUsize;
use std::process::Command;

use rayon::prelude::*;
use threes::{
    Block, Direction, Game, Hint, Start,
    agents::{Agent, ExpectimaxAgent, ExpectimaxConfig, GreedyAgent, GreedyConfig, Heuristic},
    board,
    evaluation::{evaluate, evaluate_parallel, play_episode},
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
    let mut search = ExpectimaxAgent::new(0, &ExpectimaxConfig::default());
    let direction = search.act(board, Hint::new(Block::B24));
    assert!(board.swipe(direction).is_won());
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

#[test]
fn cli_applies_depth_and_heuristic_and_rejects_zero_depth() {
    let cli = env!("CARGO_BIN_EXE_evaluate");
    let output = Command::new(cli)
        .args([
            "--games",
            "1",
            "expectimax",
            "--depth",
            "1",
            "--heuristic",
            "empty-cells",
            "--count-cards",
            "--seed",
            "42",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("Count cards true"));
    let config = ExpectimaxConfig {
        depth: NonZeroUsize::MIN,
        heuristic: Heuristic::EmptyCells,
        count_cards: true,
    };
    let result = play_episode::<ExpectimaxAgent>(42, 43, Start::Normal, &config);
    let mean = report
        .lines()
        .find(|line| line.starts_with("Mean"))
        .unwrap();
    assert_eq!(
        mean.split_whitespace().collect::<Vec<_>>().join(" "),
        format!("Mean {}.00 {}.00", result.score, result.moves)
    );
    let invalid = Command::new(cli)
        .args(["expectimax", "--depth", "0", "--games", "1"])
        .output()
        .unwrap();
    assert_eq!(invalid.status.code(), Some(2));
}
