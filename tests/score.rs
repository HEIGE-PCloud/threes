use threes::{Block::*, Board, Direction, board};

#[test]
fn each_block_scores_by_rank() {
    for (block, expected) in [
        (B1, 0),
        (B2, 0),
        (B3, 3),
        (B6, 9),
        (B12, 27),
        (B24, 81),
        (B48, 243),
        (B96, 729),
        (B192, 2_187),
        (B384, 6_561),
        (B768, 19_683),
        (B1536, 59_049),
        (B3072, 177_147),
        (B6144, 531_441),
        (B12288, 1_594_323),
    ] {
        assert_eq!(block.score(), expected, "{block:?}");
    }
}

#[test]
fn empty_board_scores_zero() {
    assert_eq!(Board::default().score(), 0);
}

#[test]
fn board_score_counts_each_block_even_after_winning() {
    let board = board![
        1, 2, 3,     _;
        _, 6, _,     _;
        _, _, 6,     _;
        _, _, _, 12288;
    ];
    assert_eq!(board.score(), 3 + 9 + 9 + 1_594_323);
}

#[test]
fn merging_replaces_both_original_scores() {
    let board = board![
        48, 48, _, _;
         _,  _, _, _;
         _,  _, _, _;
         _,  _, _, _;
    ];
    assert_eq!(board.score(), 486);
    assert_eq!(board.swipe(Direction::Left).score(), 729);
}

#[test]
fn block_sum_is_preserved_by_merges_and_increases_by_the_spawn() {
    let board = board![
         1,  2, _, _;
        48, 48, _, _;
         _,  _, _, _;
         _,  _, _, _;
    ];
    assert_eq!(board.block_sum(), 99);
    let after = board.swipe(Direction::Left);
    assert_eq!(after.block_sum(), board.block_sum());
    assert_eq!(after.spawn((0, 3), B24).block_sum(), 123);
}
