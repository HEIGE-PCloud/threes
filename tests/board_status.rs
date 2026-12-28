use threes::{Board, BoardStatus, Direction, board};

#[test]
fn winning_block_takes_priority_over_available_moves() {
    let board = board![
        _, _,     _, _;
        _, 3, 12288, _;
        _, 3,     _, _;
        _, _,     _, _;
    ];

    assert_eq!(board.board_status(), BoardStatus::Won);
}

#[test]
fn winning_block_takes_priority_over_a_blocked_board() {
    let board = board![
        3, 6, 3,     6;
        6, 3, 6,     3;
        3, 6, 3,     6;
        6, 3, 6, 12288;
    ];

    assert_eq!(board.board_status(), BoardStatus::Won);
}

#[test]
fn winning_pair_is_in_progress_until_merged() {
    let board = board![
        6144, 6144, 3, 6;
           6,    3, 6, 3;
           3,    6, 3, 6;
           6,    3, 6, 3;
    ];

    assert!(!board.is_won());
    assert_eq!(board.board_status(), BoardStatus::InProgress);

    let merged = board.swipe(Direction::Left);
    assert!(merged.is_won());
    assert_eq!(merged.board_status(), BoardStatus::Won);
}

#[test]
fn empty_board_is_lost_because_no_swipe_changes_it() {
    assert_eq!(Board::default().board_status(), BoardStatus::Lost);
}

#[test]
fn diagonal_matches_cannot_save_a_full_board() {
    let board = board![
        3, 6, 3, 6;
        6, 3, 6, 3;
        3, 6, 3, 6;
        6, 3, 6, 3;
    ];

    assert_eq!(board.board_status(), BoardStatus::Lost);
}

#[test]
fn adjacent_ones_and_adjacent_twos_do_not_count_as_merges() {
    let board = board![
        1, 1, 3, 6;
        1, 1, 6, 3;
        3, 6, 2, 2;
        6, 3, 2, 2;
    ];

    assert_eq!(board.board_status(), BoardStatus::Lost);
}

#[test]
fn a_single_block_can_move_without_merging() {
    let board = board![
        1, _, _, _;
        _, _, _, _;
        _, _, _, _;
        _, _, _, _;
    ];

    assert_eq!(board.board_status(), BoardStatus::InProgress);
}

#[test]
fn board_is_in_progress_when_only_a_right_swipe_can_move_blocks() {
    let board = board![
        3, 6, 3, _;
        6, 3, 6, _;
        3, 6, 3, _;
        6, 3, 6, _;
    ];

    assert_eq!(board.board_status(), BoardStatus::InProgress);
}

#[test]
fn full_board_with_one_horizontal_merge_is_in_progress() {
    let board = board![
        3, 6,  3,  6;
        6, 3,  6,  3;
        3, 6,  3,  6;
        6, 3, 12, 12;
    ];

    assert_eq!(board.board_status(), BoardStatus::InProgress);
}

#[test]
fn full_board_with_one_vertical_merge_is_in_progress() {
    let board = board![
        3, 6, 3,  6;
        6, 3, 6,  3;
        3, 6, 3, 12;
        6, 3, 6, 12;
    ];

    assert_eq!(board.board_status(), BoardStatus::InProgress);
}

#[test]
fn full_board_with_only_a_one_two_pair_is_in_progress() {
    let board = board![
        3, 6, 3, 6;
        6, 1, 2, 3;
        3, 6, 3, 6;
        6, 3, 6, 3;
    ];

    assert_eq!(board.board_status(), BoardStatus::InProgress);
}

#[test]
fn full_board_with_only_a_two_one_pair_is_in_progress() {
    let board = board![
        3, 6, 3, 6;
        6, 3, 2, 3;
        3, 6, 1, 6;
        6, 3, 6, 3;
    ];

    assert_eq!(board.board_status(), BoardStatus::InProgress);
}

#[test]
fn only_won_and_lost_are_terminal() {
    assert!(BoardStatus::Won.is_terminal());
    assert!(BoardStatus::Lost.is_terminal());
    assert!(!BoardStatus::InProgress.is_terminal());

    assert!(!BoardStatus::Won.is_in_progress());
    assert!(!BoardStatus::Lost.is_in_progress());
    assert!(BoardStatus::InProgress.is_in_progress());
}
