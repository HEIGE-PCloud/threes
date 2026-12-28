use threes::{Block::*, Corner::*, Game, Start};

#[test]
fn normal_start_deals_nine_ordinary_blocks() {
    let game = Game::new(42, Start::Normal);
    let board = game.board();
    assert_eq!(board.iter().flatten().count(), 9);
    assert!(board.iter().flatten().all(|&b| matches!(b, B1 | B2 | B3)));
    assert!(game.hint().is_normal());
    assert_eq!(game.moves(), 0);
}

#[test]
fn boost_reserves_the_selected_corner_and_deals_eight_ordinary_blocks() {
    for (corner, index) in [
        (TopLeft, 0),
        (TopRight, 3),
        (BottomLeft, 12),
        (BottomRight, 15),
    ] {
        for block in [B6, B192, B1536] {
            let game = Game::new(42, Start::Boost { block, corner });
            let board = game.board();
            assert_eq!(board.iter().nth(index), Some(&Some(block)));
            assert_eq!(board.iter().flatten().count(), 9);
            assert_eq!(
                board
                    .iter()
                    .flatten()
                    .filter(|&&b| matches!(b, B1 | B2 | B3))
                    .count(),
                8
            );
            assert!(game.hint().is_normal());
            assert_eq!(game.moves(), 0);
        }
    }
}

#[test]
fn same_seed_and_start_reproduce_the_board_and_hint() {
    for start in [
        Start::Normal,
        Start::Boost {
            block: B192,
            corner: BottomRight,
        },
    ] {
        let a = Game::new(123, start);
        let b = Game::new(123, start);
        assert_eq!(a.board(), b.board());
        assert_eq!(a.hint(), b.hint());
    }
}

#[test]
#[should_panic(expected = "Invalid boost block")]
fn ordinary_blocks_cannot_be_used_as_boosts() {
    Game::new(
        42,
        Start::Boost {
            block: B3,
            corner: TopLeft,
        },
    );
}

#[test]
#[should_panic(expected = "Invalid boost block")]
fn boost_cannot_exceed_one_eighth_of_the_winning_block() {
    Game::new(
        42,
        Start::Boost {
            block: B3072,
            corner: TopLeft,
        },
    );
}
