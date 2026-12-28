use rand::{SeedableRng, rngs::StdRng};
use threes::{Block::*, Hint};

#[test]
fn previous_steps_down_one_rank_at_a_time() {
    let ranks = [
        B1, B2, B3, B6, B12, B24, B48, B96, B192, B384, B768, B1536, B3072, B6144, B12288,
    ];
    assert_eq!(B1.previous(), None);
    for pair in ranks.windows(2) {
        assert_eq!(pair[1].previous(), Some(pair[0]));
    }
}

#[test]
fn normal_hints_only_offer_their_own_block() {
    let mut rng = StdRng::seed_from_u64(42);
    for block in [B1, B2, B3] {
        let hint = Hint::new(block);
        assert!(hint.is_normal());
        assert!(!hint.is_bonus());
        assert!(hint.candidates().eq([block]));
        assert_eq!(hint.resolve(&mut rng), block);
    }
}

#[test]
fn bonus_hints_stop_at_six() {
    let six = Hint::new(B6);
    assert!(six.is_bonus());
    assert!(six.candidates().eq([B6]));
    assert!(Hint::new(B12).candidates().eq([B12, B6]));
    assert!(Hint::new(B24).candidates().eq([B24, B12, B6]));
}

#[test]
fn larger_bonus_hints_offer_only_three_consecutive_blocks() {
    assert!(Hint::new(B48).candidates().eq([B48, B24, B12]));
    assert!(Hint::new(B96).candidates().eq([B96, B48, B24]));
}

#[test]
fn resolving_a_bonus_only_yields_displayed_blocks() {
    let mut rng = StdRng::seed_from_u64(42);
    for highest in [B6, B12, B24, B96] {
        let hint = Hint::new(highest);
        let draws: [_; 100] = std::array::from_fn(|_| hint.resolve(&mut rng));
        for block in draws {
            assert!(hint.candidates().any(|candidate| candidate == block));
        }
        for candidate in hint.candidates() {
            assert!(draws.contains(&candidate));
        }
    }
}
