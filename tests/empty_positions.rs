use threes::{Board, board};

#[test]
fn empty_board_yields_every_position_in_row_order() {
    let board = Board::default();
    let expected = (0..Board::ROWS).flat_map(|row| (0..Board::COLS).map(move |col| (row, col)));
    assert!(board.empty_positions().eq(expected));
}

#[test]
fn empty_positions_skip_occupied_cells() {
    let board = board![
        1, _, 2, 3;
        6, 1, 3, _;
        _, 2, _, 1;
        3, 1, 2, 6;
    ];

    assert!(board.is_empty((0, 1)));
    assert!(!board.is_empty((1, 0)));
    assert!(board.empty_positions().eq([(0, 1), (1, 3), (2, 0), (2, 2)]));
}

#[test]
fn full_board_has_no_empty_positions() {
    let board = board![
        1, 2, 3, 6;
        1, 2, 3, 6;
        1, 2, 3, 6;
        1, 2, 3, 6;
    ];
    assert_eq!(board.empty_positions().next(), None);
}
