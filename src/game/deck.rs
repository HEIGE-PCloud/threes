use rand::Rng;
use rand::prelude::SliceRandom;

pub struct Deck<T, const N: usize> {
    cards: [T; N],
    next: usize,
}

impl<T: Copy, const N: usize> Deck<T, N> {
    pub fn new(mut cards: [T; N], rng: &mut impl Rng) -> Self {
        const {
            assert!(N > 0, "Deck cannot be empty");
        }
        cards.shuffle(rng);
        Self { cards, next: 0 }
    }

    pub fn draw(&mut self, rng: &mut impl Rng) -> T {
        let result = self.cards[self.next];
        self.next += 1;
        if self.next == N {
            self.next = 0;
            self.cards.shuffle(rng);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn single_card_deck() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut deck = Deck::new([1], &mut rng);
        assert!((0..100).all(|_| deck.draw(&mut rng) == 1));
    }

    #[test]
    fn draws_each_card_once_per_cycle() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut deck = Deck::new([1, 1, 2, 3], &mut rng);

        for _ in 0..3 {
            let mut drawn = std::array::from_fn(|_| deck.draw(&mut rng));
            drawn.sort();
            assert_eq!(drawn, [1, 1, 2, 3]);
        }
    }

    #[test]
    fn draws_in_shuffled_order() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut reference_rng = StdRng::seed_from_u64(42);
        let mut expected = [1, 2, 3, 4, 5, 6];
        let mut deck = Deck::new(expected, &mut rng);

        for _ in 0..3 {
            expected.shuffle(&mut reference_rng);
            for card in expected {
                assert_eq!(deck.draw(&mut rng), card);
            }
        }
    }

    #[test]
    fn same_seed_same_draws() {
        let cards = [1, 2, 3, 4, 5, 6];
        let mut rng_a = StdRng::seed_from_u64(123);
        let mut rng_b = StdRng::seed_from_u64(123);
        let mut deck_a = Deck::new(cards, &mut rng_a);
        let mut deck_b = Deck::new(cards, &mut rng_b);

        for i in 0..100 {
            assert_eq!(deck_a.draw(&mut rng_a), deck_b.draw(&mut rng_b), "draw {i}");
        }
    }
}
