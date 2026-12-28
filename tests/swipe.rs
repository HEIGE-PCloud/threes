//! A swipe moves and merges existing blocks. Spawning is a separate step.

use threes::{Direction, board};

#[test]
fn swipe_up_simple() {
    let board = board![
        _, _, _, _;
        _, 1, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
        _, 1, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None, Some((3, 1)), None, None]);
}

#[test]
fn swipe_down_simple() {
    let board = board![
        _, _, _, _;
        _, 1, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
        _, _, _, _;
        _, _, _, _;
        _, 1, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None, Some((0, 1)), None, None]);
}

#[test]
fn swipe_left_simple() {
    let board = board![
        _, _, _, _;
        _, 1, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
        _, _, _, _;
        1, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None, Some((1, 3)), None, None]);
}

#[test]
fn swipe_right_simple() {
    let board = board![
        _, _, _, _;
        _, 1, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
        _, _, _, _;
        _, _, 1, _;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None, Some((1, 0)), None, None]);
}

#[test]
fn swipe_up_keeps_an_empty_board_empty() {
    let board = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_down_keeps_an_empty_board_empty() {
    let board = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_left_keeps_an_empty_board_empty() {
    let board = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_right_keeps_an_empty_board_empty() {
    let board = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_up_keeps_blocks_at_the_edge() {
    let board = board![
        1, 2, 3, 3;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
        1, 2, 3, 3;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_down_keeps_blocks_at_the_edge() {
    let board = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        1, 2, 3, 3;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
        1, 2, 3, 3;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_left_keeps_blocks_at_the_edge() {
    let board = board![
        1, _, _, _;
        2, _, _, _;
        3, _, _, _;
        3, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
        1, _, _, _;
        2, _, _, _;
        3, _, _, _;
        3, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_right_keeps_blocks_at_the_edge() {
    let board = board![
        _, _, _, 1;
        _, _, _, 2;
        _, _, _, 3;
        _, _, _, 3;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
        _, _, _, 1;
        _, _, _, 2;
        _, _, _, 3;
        _, _, _, 3;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_up_leaves_a_blocked_full_board_unchanged() {
    let board = board![
           1,    3,   12,  192;
           1,    6,   24,  384;
           3,    2,   48,  768;
           6,    2,   96, 1536;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
           1,    3,   12,  192;
           1,    6,   24,  384;
           3,    2,   48,  768;
           6,    2,   96, 1536;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_down_leaves_a_blocked_full_board_unchanged() {
    let board = board![
           6,    2,   96, 1536;
           3,    2,   48,  768;
           1,    6,   24,  384;
           1,    3,   12,  192;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
           6,    2,   96, 1536;
           3,    2,   48,  768;
           1,    6,   24,  384;
           1,    3,   12,  192;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_left_leaves_a_blocked_full_board_unchanged() {
    let board = board![
           1,    1,    3,    6;
           3,    6,    2,    2;
          12,   24,   48,   96;
         192,  384,  768, 1536;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
           1,    1,    3,    6;
           3,    6,    2,    2;
          12,   24,   48,   96;
         192,  384,  768, 1536;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_right_leaves_a_blocked_full_board_unchanged() {
    let board = board![
           6,    3,    1,    1;
           2,    2,    6,    3;
          96,   48,   24,   12;
        1536,  768,  384,  192;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
           6,    3,    1,    1;
           2,    2,    6,    3;
          96,   48,   24,   12;
        1536,  768,  384,  192;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [None; 4]);
}

#[test]
fn swipe_up_moves_only_one_cell_across_gaps() {
    let board = board![
        _, 3, _, 1;
        _, _, 6, _;
        _, _, _, 2;
        1, 3, 2, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
        _, 3, 6, 1;
        _, _, _, 2;
        1, 3, 2, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((3, 0)), Some((3, 1)), Some((3, 2)), Some((3, 3))]
    );
}

#[test]
fn swipe_down_moves_only_one_cell_across_gaps() {
    let board = board![
        1, 3, 2, _;
        _, _, _, 2;
        _, _, 6, _;
        _, 3, _, 1;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
        _, _, _, _;
        1, 3, 2, _;
        _, _, _, 2;
        _, 3, 6, 1;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 0)), Some((0, 1)), Some((0, 2)), Some((0, 3))]
    );
}

#[test]
fn swipe_left_moves_only_one_cell_across_gaps() {
    let board = board![
        _, _, _, 1;
        3, _, _, 3;
        _, 6, _, 2;
        1, _, 2, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
        _, _, 1, _;
        3, _, 3, _;
        6, _, 2, _;
        1, 2, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 3)), Some((1, 3)), Some((2, 3)), Some((3, 3))]
    );
}

#[test]
fn swipe_right_moves_only_one_cell_across_gaps() {
    let board = board![
        1, _, _, _;
        3, _, _, 3;
        2, _, 6, _;
        _, 2, _, 1;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
        _, 1, _, _;
        _, 3, _, 3;
        _, 2, _, 6;
        _, _, 2, 1;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 0)), Some((1, 0)), Some((2, 0)), Some((3, 0))]
    );
}

#[test]
fn swipe_up_fills_vacated_cells_without_merging_moving_blocks() {
    let board = board![
         _,  _,  _,  _;
         1,  3, 12,  _;
         2,  3,  6,  2;
         3,  6,  2,  1;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
         1,  3, 12,  _;
         2,  3,  6,  2;
         3,  6,  2,  1;
         _,  _,  _,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((3, 0)), Some((3, 1)), Some((3, 2)), Some((3, 3))]
    );
}

#[test]
fn swipe_down_fills_vacated_cells_without_merging_moving_blocks() {
    let board = board![
         3,  6,  2,  1;
         2,  3,  6,  2;
         1,  3, 12,  _;
         _,  _,  _,  _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
         _,  _,  _,  _;
         3,  6,  2,  1;
         2,  3,  6,  2;
         1,  3, 12,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 0)), Some((0, 1)), Some((0, 2)), Some((0, 3))]
    );
}

#[test]
fn swipe_left_fills_vacated_cells_without_merging_moving_blocks() {
    let board = board![
         _,  1,  2,  3;
         _,  3,  3,  6;
         _, 12,  6,  2;
         _,  _,  2,  1;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
         1,  2,  3,  _;
         3,  3,  6,  _;
        12,  6,  2,  _;
         _,  2,  1,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 3)), Some((1, 3)), Some((2, 3)), Some((3, 3))]
    );
}

#[test]
fn swipe_right_fills_vacated_cells_without_merging_moving_blocks() {
    let board = board![
         3,  2,  1,  _;
         6,  3,  3,  _;
         2,  6, 12,  _;
         1,  2,  _,  _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
         _,  3,  2,  1;
         _,  6,  3,  3;
         _,  2,  6, 12;
         _,  1,  2,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 0)), Some((1, 0)), Some((2, 0)), Some((3, 0))]
    );
}

#[test]
fn swipe_up_merges_one_and_two_in_either_order_but_keeps_twins() {
    let board = board![
        1, 2, 1, 2;
        2, 1, 1, 2;
        _, _, _, _;
        _, _, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
        3, 3, 1, 2;
        _, _, 1, 2;
        _, _, _, _;
        _, _, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((3, 0)), Some((3, 1)), None, None]);
}

#[test]
fn swipe_down_merges_one_and_two_in_either_order_but_keeps_twins() {
    let board = board![
        _, _, _, _;
        _, _, _, _;
        2, 1, 1, 2;
        1, 2, 1, 2;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
        _, _, _, _;
        _, _, _, _;
        _, _, 1, 2;
        3, 3, 1, 2;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 0)), Some((0, 1)), None, None]);
}

#[test]
fn swipe_left_merges_one_and_two_in_either_order_but_keeps_twins() {
    let board = board![
        1, 2, _, _;
        2, 1, _, _;
        1, 1, _, _;
        2, 2, _, _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
        3, _, _, _;
        3, _, _, _;
        1, 1, _, _;
        2, 2, _, _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 3)), Some((1, 3)), None, None]);
}

#[test]
fn swipe_right_merges_one_and_two_in_either_order_but_keeps_twins() {
    let board = board![
        _, _, 2, 1;
        _, _, 1, 2;
        _, _, 1, 1;
        _, _, 2, 2;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
        _, _, _, 3;
        _, _, _, 3;
        _, _, 1, 1;
        _, _, 2, 2;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 0)), Some((1, 0)), None, None]);
}

#[test]
fn swipe_up_merges_only_the_first_available_pair_in_each_line() {
    let board = board![
         3,  1,  6,  2;
         3,  2,  6,  1;
         3,  3, 12,  2;
         3,  3,  _,  1;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
         6,  3, 12,  3;
         3,  3, 12,  2;
         3,  3,  _,  1;
         _,  _,  _,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((3, 0)), Some((3, 1)), Some((3, 2)), Some((3, 3))]
    );
}

#[test]
fn swipe_down_merges_only_the_first_available_pair_in_each_line() {
    let board = board![
         3,  3,  _,  1;
         3,  3, 12,  2;
         3,  2,  6,  1;
         3,  1,  6,  2;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
         _,  _,  _,  _;
         3,  3,  _,  1;
         3,  3, 12,  2;
         6,  3, 12,  3;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 0)), Some((0, 1)), Some((0, 2)), Some((0, 3))]
    );
}

#[test]
fn swipe_left_merges_only_the_first_available_pair_in_each_line() {
    let board = board![
         3,  3,  3,  3;
         1,  2,  3,  3;
         6,  6, 12,  _;
         2,  1,  2,  1;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
         6,  3,  3,  _;
         3,  3,  3,  _;
        12, 12,  _,  _;
         3,  2,  1,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 3)), Some((1, 3)), Some((2, 3)), Some((3, 3))]
    );
}

#[test]
fn swipe_right_merges_only_the_first_available_pair_in_each_line() {
    let board = board![
         3,  3,  3,  3;
         3,  3,  2,  1;
         _, 12,  6,  6;
         1,  2,  1,  2;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
         _,  3,  3,  6;
         _,  3,  3,  3;
         _,  _, 12, 12;
         _,  1,  2,  3;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 0)), Some((1, 0)), Some((2, 0)), Some((3, 0))]
    );
}

#[test]
fn swipe_up_merges_behind_blocked_tiles_on_a_full_board() {
    let board = board![
         6,  1,  6,  2;
         3,  1, 12,  3;
         3,  2, 24,  6;
        12,  6, 24, 12;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
         6,  1,  6,  2;
         6,  3, 12,  3;
        12,  6, 48,  6;
         _,  _,  _, 12;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((3, 0)), Some((3, 1)), Some((3, 2)), None]);
}

#[test]
fn swipe_down_merges_behind_blocked_tiles_on_a_full_board() {
    let board = board![
        12,  6, 24, 12;
         3,  2, 24,  6;
         3,  1, 12,  3;
         6,  1,  6,  2;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
         _,  _,  _, 12;
        12,  6, 48,  6;
         6,  3, 12,  3;
         6,  1,  6,  2;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 0)), Some((0, 1)), Some((0, 2)), None]);
}

#[test]
fn swipe_left_merges_behind_blocked_tiles_on_a_full_board() {
    let board = board![
         6,  3,  3, 12;
         1,  1,  2,  6;
         6, 12, 24, 24;
         2,  3,  6, 12;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
         6,  6, 12,  _;
         1,  3,  6,  _;
         6, 12, 48,  _;
         2,  3,  6, 12;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 3)), Some((1, 3)), Some((2, 3)), None]);
}

#[test]
fn swipe_right_merges_behind_blocked_tiles_on_a_full_board() {
    let board = board![
        12,  3,  3,  6;
         6,  2,  1,  1;
        24, 24, 12,  6;
        12,  6,  3,  2;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
         _, 12,  6,  6;
         _,  6,  3,  1;
         _, 48, 12,  6;
        12,  6,  3,  2;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 0)), Some((1, 0)), Some((2, 0)), None]);
}

#[test]
fn swipe_up_handles_blocked_moving_and_merging_lines_together() {
    let board = board![
         1,  _,  2,  3;
         3,  _,  2,  6;
         _,  _, 12,  6;
         6,  _,  3,  1;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
         1,  _,  2,  3;
         3,  _,  2, 12;
         6,  _, 12,  1;
         _,  _,  3,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((3, 0)), None, None, Some((3, 3))]);
}

#[test]
fn swipe_down_handles_blocked_moving_and_merging_lines_together() {
    let board = board![
         6,  _,  3,  1;
         _,  _, 12,  6;
         3,  _,  2,  6;
         1,  _,  2,  3;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Down);
    let expected = board![
         _,  _,  3,  _;
         6,  _, 12,  1;
         3,  _,  2, 12;
         1,  _,  2,  3;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 0)), None, None, Some((0, 3))]);
}

#[test]
fn swipe_left_handles_blocked_moving_and_merging_lines_together() {
    let board = board![
         1,  3,  _,  6;
         _,  _,  _,  _;
         2,  2, 12,  3;
         3,  6,  6,  1;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
         1,  3,  6,  _;
         _,  _,  _,  _;
         2,  2, 12,  3;
         3, 12,  1,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 3)), None, None, Some((3, 3))]);
}

#[test]
fn swipe_right_handles_blocked_moving_and_merging_lines_together() {
    let board = board![
         6,  _,  3,  1;
         _,  _,  _,  _;
         3, 12,  2,  2;
         1,  6,  6,  3;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
         _,  6,  3,  1;
         _,  _,  _,  _;
         3, 12,  2,  2;
         _,  1, 12,  3;
    ];
    assert_eq!(expected, actual);
    assert_eq!(positions, [Some((0, 0)), None, None, Some((3, 0))]);
}

#[test]
fn swipe_left_merges_small_equal_blocks() {
    let board = board![
         3,  3,  _,  _;
         6,  6,  _,  _;
        12, 12,  _,  _;
        24, 24,  _,  _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Left);
    let expected = board![
         6,  _,  _,  _;
        12,  _,  _,  _;
        24,  _,  _,  _;
        48,  _,  _,  _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 3)), Some((1, 3)), Some((2, 3)), Some((3, 3))]
    );
}

#[test]
fn swipe_up_merges_medium_equal_blocks() {
    let board = board![
         48,  96, 192, 384;
         48,  96, 192, 384;
          _,   _,   _,   _;
          _,   _,   _,   _;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Up);
    let expected = board![
         96, 192, 384, 768;
          _,   _,   _,   _;
          _,   _,   _,   _;
          _,   _,   _,   _;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((3, 0)), Some((3, 1)), Some((3, 2)), Some((3, 3))]
    );
}

#[test]
fn swipe_right_merges_large_blocks_including_the_winning_pair() {
    let board = board![
            _,     _,   768,   768;
            _,     _,  1536,  1536;
            _,     _,  3072,  3072;
            _,     _,  6144,  6144;
    ];
    let (actual, positions) = board.swipe_with_positions(Direction::Right);
    let expected = board![
            _,     _,     _,  1536;
            _,     _,     _,  3072;
            _,     _,     _,  6144;
            _,     _,     _, 12288;
    ];
    assert_eq!(expected, actual);
    assert_eq!(
        positions,
        [Some((0, 0)), Some((1, 0)), Some((2, 0)), Some((3, 0))]
    );
}
