use clap::ValueEnum;
use rayon::iter::ParallelIterator;
use threes::{
    Block, Board, Corner, Direction, Game, Hint, Start,
    agents::{Agent, GreedyAgent, GreedyConfig, Heuristic, RandomAgent, TieBreaking},
    evaluation::{
        EpisodeResult, Statistics, evaluate, evaluate_batch, evaluate_parallel, play_episode,
        summarize,
    },
};

#[test]
fn recorded_inputs_reproduce_the_episode() {
    let result = play_episode::<RandomAgent>(123, 42, Start::Normal, &());
    let replay =
        play_episode::<RandomAgent>(result.game_seed, result.agent_seed, result.start, &());

    assert_eq!(replay, result);
}

#[test]
fn episode_matches_a_manually_played_boosted_game() {
    let start = Start::Boost {
        block: Block::B192,
        corner: Corner::BottomRight,
    };
    let result = play_episode::<RandomAgent>(123, 42, start, &());
    let mut game = Game::new(123, start);
    let mut agent = RandomAgent::new(42, &());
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
        type Config = ();

        fn new(_: u64, _: &Self::Config) -> Self {
            Self
        }

        fn act(&mut self, _: Board, _: Hint) -> Direction {
            Direction::Up
        }
    }

    play_episode::<AlwaysUp>(123, 42, Start::Normal, &());
}

#[test]
fn parallel_evaluate_eq_sequential_evaluate() {
    let seeds: Vec<_> = (0..100).map(|i| (i, i + 100)).collect();

    let sequential: Vec<_> = evaluate::<RandomAgent>(seeds.clone(), Start::Normal, &()).collect();

    let parallel: Vec<_> = evaluate_parallel::<RandomAgent>(seeds, Start::Normal, &()).collect();

    assert_eq!(sequential, parallel);
}

#[test]
fn empty_batch_has_no_summary() {
    assert_eq!(summarize(&[]), None);
    assert_eq!(Statistics::new(vec![f64::NAN]), None);
}

#[test]
fn statistics_interpolate_and_use_population_variance() {
    let stats = Statistics::new(vec![30.0, 10.0, 0.0, 20.0]).unwrap();
    assert_eq!(stats.mean, 15.0);
    assert_eq!(stats.std_dev, 125.0_f64.sqrt());
    assert_eq!(stats.min, 0.0);
    assert!((stats.p10 - 3.0).abs() < 1e-12);
    assert_eq!(stats.median, 15.0);
    assert!((stats.p90 - 27.0).abs() < 1e-12);
    assert_eq!(stats.max, 30.0);
}

#[test]
fn one_game_has_zero_variance() {
    let result = play_episode::<RandomAgent>(123, 42, Start::Normal, &());
    let summary = summarize(&[result]).unwrap();
    assert_eq!(summary.scores.std_dev, 0.0);
    assert_eq!(summary.scores.median, result.score as f64);
    assert_eq!(summary.moves.p10, result.moves as f64);
    assert_eq!(summary.moves.p90, result.moves as f64);
}

#[test]
fn summary_counts_largest_blocks_in_rank_order() {
    let episode = |score, moves, largest_block| EpisodeResult {
        game_seed: 0,
        agent_seed: 1,
        start: Start::Normal,
        score,
        moves,
        largest_block,
    };
    let results = [
        episode(300, 50, Block::B48),
        episode(120, 30, Block::B12),
        episode(360, 40, Block::B48),
    ];
    let summary = summarize(&results).unwrap();

    assert_eq!(summary.episodes, 3);
    assert_eq!(summary.scores.mean, 260.0);
    assert_eq!(summary.moves.median, 40.0);
    assert_eq!(
        summary.largest_blocks.into_iter().collect::<Vec<_>>(),
        [(Block::B12, 1), (Block::B48, 2)]
    );
}

#[test]
fn parallel_and_sequential_evaluation_use_the_same_greedy_config() {
    let seeds: Vec<_> = (0..32).map(|i| (i, i + 32)).collect();
    for &heuristic in Heuristic::value_variants() {
        for tie_breaking in [TieBreaking::Deterministic, TieBreaking::Random] {
            let config = GreedyConfig {
                heuristic,
                tie_breaking,
                use_hint: true,
            };
            let sequential: Vec<_> =
                evaluate::<GreedyAgent>(seeds.iter().copied(), Start::Normal, &config).collect();
            let parallel: Vec<_> =
                evaluate_parallel::<GreedyAgent>(seeds.clone(), Start::Normal, &config).collect();
            assert_eq!(parallel, sequential);
        }
    }
}

#[test]
fn batch_uses_consecutive_seed_ranges_even_across_wraparound() {
    let start = Start::Normal;
    let seeds = [(u64::MAX, 2), (0, 3), (1, 4)];
    let expected: Vec<_> = evaluate::<RandomAgent>(seeds, start, &()).collect();
    let games = std::num::NonZeroUsize::new(seeds.len()).unwrap();
    let batch = evaluate_batch::<RandomAgent>(games, u64::MAX, start, &());
    assert_eq!(batch, summarize(&expected).unwrap());
}

#[test]
fn wins_require_the_final_merge() {
    let mut episode = play_episode::<RandomAgent>(123, 42, Start::Normal, &());
    episode.largest_block = Block::B6144;
    let loss = episode;
    assert_eq!(summarize(&[loss]).unwrap().win_rate(), 0.);
    episode.largest_block = Block::B12288;
    let batch = summarize(&[loss, episode, loss]).unwrap();
    assert_eq!(batch.wins(), 1);
    assert_eq!(batch.win_rate(), 1. / 3.);
    assert!(batch.to_string().contains("Wins (12288) 1/3 (33.3333%)"));
}
