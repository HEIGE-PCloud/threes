use threes::{
    agents::{Agent, GreedyAgent, GreedyConfig, RandomAgent, TieBreaking},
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
