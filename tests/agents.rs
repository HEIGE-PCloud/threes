use threes::{
    agents::{Agent, GreedyAgent, GreedyConfig, Heuristic, RandomAgent, TieBreaking},
    board,
    game::{Block, Direction, Game, Hint, Start},
};

#[test]
fn random_agent_takes_the_only_legal_swipe() {
    let board = board![
        1, 3, 6, _;
        3, 6, 3, _;
        6, 3, 6, _;
        3, 6, 3, _;
    ];
    let mut agent = RandomAgent::new(42, &());

    assert_eq!(agent.act(board, Hint::new(Block::B1)), Direction::Right);
}

#[test]
fn same_seed_reproduces_legal_moves_through_a_whole_game() {
    let mut game = Game::new(123, Start::Normal);
    let mut first = RandomAgent::new(42, &());
    let mut second = RandomAgent::new(42, &());

    loop {
        let direction = first.act(game.board(), game.hint());
        assert_eq!(direction, second.act(game.board(), game.hint()));

        let (status, moved) = game.step(direction);
        assert!(moved, "blocked swipe {direction:?} on {:?}", game.board());
        if status.is_terminal() {
            break;
        }
    }
}

#[test]
fn greedy_breaks_ties_in_fixed_order_by_default() {
    let tied = board![
        _, _, _, _;
        _, 3, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    for seed in 0..8 {
        let mut agent = GreedyAgent::new(seed, &GreedyConfig::default());
        assert_eq!(agent.act(tied, Hint::new(Block::B1)), Direction::Right);
    }
}

#[test]
fn random_ties_are_reproducible_and_only_select_best_moves() {
    // Left and right merge the 6s. Down is legal but scores less.
    let board = board![
        6, 6, 3, 1;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let config = GreedyConfig {
        tie_breaking: TieBreaking::Random,
        ..GreedyConfig::default()
    };
    let mut first = GreedyAgent::new(42, &config);
    let mut second = GreedyAgent::new(42, &config);
    let hint = Hint::new(Block::B1);
    let choices = std::array::from_fn::<_, 32, _>(|_| {
        let direction = first.act(board, hint);
        assert_eq!(direction, second.act(board, hint));
        assert!(matches!(direction, Direction::Left | Direction::Right));
        direction
    });
    assert!(choices.contains(&Direction::Left));
    assert!(choices.contains(&Direction::Right));
}

#[test]
fn greedy_can_trade_one_high_scoring_merge_for_two_smaller_merges() {
    let board = board![
        12, 12, 1, 3;
         3,  6, 2, 3;
         _,  _, _, _;
         _,  _, _, _;
    ];
    let hint = Hint::new(Block::B1);
    let mut score = GreedyAgent::new(42, &GreedyConfig::default());
    let mut space = GreedyAgent::new(
        42,
        &GreedyConfig {
            heuristic: Heuristic::EmptyCells,
            ..GreedyConfig::default()
        },
    );

    // Right merges the 12s for 27 points. Up merges 1+2 and 3+3 for 6 points.
    assert_eq!(score.act(board, hint), Direction::Right);
    assert_eq!(space.act(board, hint), Direction::Up);
}

#[test]
fn snake_weights_decrease_along_alternating_rows() {
    for step in 0..16 {
        let row = step / 4;
        let col = if row % 2 == 0 { step % 4 } else { 3 - step % 4 };
        let board = threes::Board::default().spawn((row, col), Block::B1);
        assert_eq!(Heuristic::SnakeLinear.evaluate(&board), 15 - step as i64);
        assert_eq!(
            Heuristic::SnakeExponential.evaluate(&board),
            1 << (15 - step)
        );
    }
}

#[test]
fn snake_scores_use_face_values_and_ignore_empty_cells() {
    let board = board![
        1536, 768, 384, 192;
          12,  24,  48,  96;
           6,   3,   _,   _;
           _,   _,   _,   _;
    ];
    assert_eq!(Heuristic::SnakeLinear.evaluate(&board), 42_996);
    assert_eq!(Heuristic::SnakeExponential.evaluate(&board), 67_108_800);
}

#[test]
fn merge_potential_counts_each_tile_once_and_respects_low_card_rules() {
    let board = board![
        3, 3, 3, _;
        _, _, _, _;
        1, 1, _, 2;
        _, _, _, 1;
    ];
    // Nine holes, three connected 3s and one vertical 2+1 pair.
    assert_eq!(Heuristic::MergePotential.evaluate(&board), 2 * 9 + 5);
}

#[test]
fn hint_changes_which_moves_survive_on_the_last_empty_cell() {
    // Seed 20000, move 34. Swiping right with a 2 fills the last gap
    // without leaving a merge. With a 1 the same move is safe.
    let board = board![
        24,  1,  3, 1;
         3, 12, 24, 3;
         2,  2,  3, 1;
         2,  _,  2, 3;
    ];
    let mut config = GreedyConfig {
        heuristic: Heuristic::SnakeExponential,
        ..Default::default()
    };
    let two = Hint::new(Block::B2);
    assert_eq!(
        GreedyAgent::new(0, &config).act(board, two),
        Direction::Right
    );

    config.use_hint = true;
    let mut agent = GreedyAgent::new(0, &config);
    // Down spawns the 2 next to the corner and beats Left on snake value.
    assert_eq!(agent.act(board, two), Direction::Down);
    assert_eq!(agent.act(board, Hint::new(Block::B1)), Direction::Right);

    config.heuristic = Heuristic::Balanced;
    let direction = GreedyAgent::new(0, &config).act(board, two);
    let (after, positions) = board.swipe_with_positions(direction);
    let position = positions.into_iter().flatten().next().unwrap();
    assert!(
        after
            .spawn(position, Block::B2)
            .board_status()
            .is_in_progress()
    );
}

#[test]
fn balanced_agent_sets_up_the_corner_merge() {
    // Seed 20000, move 24. Left makes a 24 directly below the other 24.
    let board = board![
        24,  1, _, _;
        12, 12, _, _;
         2,  6, _, _;
         2,  2, 3, 1;
    ];
    let config = GreedyConfig {
        heuristic: Heuristic::Balanced,
        use_hint: true,
        ..Default::default()
    };
    let mut agent = GreedyAgent::new(0, &config);
    assert_eq!(agent.act(board, Hint::new(Block::B1)), Direction::Left);
}

#[test]
fn hinted_agent_takes_an_immediate_win() {
    let board = board![
        6144, 6144, _, _;
           _,    _, _, _;
           _,    _, _, _;
           _,    _, _, _;
    ];
    let config = GreedyConfig {
        heuristic: Heuristic::Balanced,
        use_hint: true,
        ..Default::default()
    };
    let mut agent = GreedyAgent::new(0, &config);
    assert_eq!(agent.act(board, Hint::new(Block::B24)), Direction::Left);
}
