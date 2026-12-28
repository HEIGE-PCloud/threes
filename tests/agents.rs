use threes::{
    agents::{Agent, RandomAgent},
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
    let mut agent = RandomAgent::new(42);

    assert_eq!(agent.act(board, Hint::new(Block::B1)), Direction::Right);
}

#[test]
fn same_seed_reproduces_legal_moves_through_a_whole_game() {
    let mut game = Game::new(123, Start::Normal);
    let mut first = RandomAgent::new(42);
    let mut second = RandomAgent::new(42);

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
