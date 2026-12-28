use threes::{Block, Board, board};

#[test]
fn spawn_uses_row_then_column_and_preserves_other_blocks() {
    let board = board![
        1, _, _, 2;
        _, 6, _, 3;
        _, _, _, _;
        3, _, _, 1;
    ];
    let actual = board.spawn((1, 2), Block::B6);
    let expected = board![
        1, _, _, 2;
        _, 6, 6, 3;
        _, _, _, _;
        3, _, _, 1;
    ];
    assert_eq!(actual, expected);
}

#[test]
fn spawn_accepts_all_four_corners() {
    let actual = Board::default()
        .spawn((0, 0), Block::B1)
        .spawn((0, 3), Block::B2)
        .spawn((3, 0), Block::B3)
        .spawn((3, 3), Block::B6);
    let expected = board![
        1, _, _, 2;
        _, _, _, _;
        _, _, _, _;
        3, _, _, 6;
    ];
    assert_eq!(actual, expected);
}

#[test]
#[should_panic(expected = "Cannot spawn a block at occupied position (2, 1)")]
fn spawn_rejects_an_occupied_cell_even_if_the_blocks_can_merge() {
    let board = board![
        _, _, _, _;
        _, _, _, _;
        _, 1, _, _;
        _, _, _, _;
    ];
    board.spawn((2, 1), Block::B2);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn spawn_rejects_an_out_of_bounds_row() {
    Board::default().spawn((Board::ROWS, 0), Block::B1);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn spawn_rejects_an_out_of_bounds_column() {
    Board::default().spawn((0, Board::COLS), Block::B1);
}
