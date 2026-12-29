use threes::{Board, board};

#[test]
fn empty_cells_still_participate_in_all_24_pairs() {
    let board = Board::default();
    assert!(board.adjacent_pairs().eq([(None, None); 24]));
}

#[test]
fn adjacent_pairs_cover_each_edge_once_without_wrapping_or_diagonals() {
    // Distinct cells make every pair identifiable, including the empty corner.
    let board = board![
           1,    2,     3,    6;
          12,   24,    48,   96;
         192,  384,   768, 1536;
        3072, 6144, 12288,    _;
    ];
    let mut actual: Vec<_> = board.adjacent_pairs().collect();
    let mut expected = Vec::new();
    for row in 0..Board::ROWS {
        for col in 0..Board::COLS {
            let cell = board.cell((row, col));
            if col > 0 {
                expected.push((board.cell((row, col - 1)), cell));
            }
            if row > 0 {
                expected.push((board.cell((row - 1, col)), cell));
            }
        }
    }
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);
}
