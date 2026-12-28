//! Block draws, hints, and placement
//!
//! These rules come from inspecting the standard mode in Threes Freeplay
//! 3.3.2 (build 2). The Apple Arcade edition has yet to be verified.
//!
//! The player sees the board and the pending hint. The game also tracks the
//! number of successful moves and two hidden decks. Each deck is shuffled at
//! the start, drawn without replacement, and reshuffled when exhausted.
//!
//! # Opening deal and ordinary draws
//!
//! The ordinary deck holds four copies each of 1, 2, and 3. Deal nine blocks
//! to distinct random cells. A boosted start uses eight ordinary blocks and
//! one boost block in the selected corner. Draw the first hint from the ordinary
//! deck, leaving two cards for a normal start or three for a boosted start.
//!
//! An ordinary hint shows the exact block that will enter on the next
//! successful swipe. The draw happens when the hint is prepared.
//!
//! # Bonus deck
//!
//! The bonus deck contains 20 zeros and a single 1. Leave it untouched until
//! 22 successful moves have been completed. The first bonus draw prepares
//! the hint for move 23. From then on, draw once for each new hint.
//!
//! Let M be the largest block on the board when preparing the hint.
//! A 1 with M >= 48 gives a bonus hint and leaves the ordinary deck untouched.
//! Otherwise draw an ordinary card. Even when M < 48, the bonus draw is spent.
//!
//! Each complete cycle of 21 draws contains exactly one bonus opportunity.
//! Back-to-back bonuses are possible only across a reshuffle.
//!
//! # Bonus hints
//!
//! Eligible values double from 6 through M / 8. Show all values if there are
//! at most three. Otherwise choose uniformly among windows of three consecutive
//! values. The game picks a value uniformly from the displayed hint at spawn time.
//!
//! For M = 768, the hints are `[6, 12, 24]`, `[12, 24, 48]`, and `[24, 48, 96]`.
//! Every hint includes 24, so it spawns with probability 1/3 given a bonus.
//! Only the first hint includes 6, so it spawns with probability 1/9.
//!
//! # Resolving a swipe
//!
//! 1. Apply `Board::swipe`. If the board is unchanged, stop. Keep the pending
//!    hint, both decks, and the successful move count unchanged.
//! 2. Choose uniformly among rows (horizontal swipe) or columns (vertical
//!    swipe) where a block moved or merged. An empty edge cell alone does
//!    not qualify a line.
//! 3. Resolve the pending hint and place the block on the opposite edge of
//!    the chosen line. A merge during this swipe cannot change the values
//!    offered by the current hint.
//! 4. If play continues, increment the successful move count, then prepare
//!    the next hint using the updated board and count.

use rand::{
    Rng, SeedableRng,
    rngs::StdRng,
    seq::{IteratorRandom, SliceRandom},
};

use crate::{Block, Board, Deck, Direction, Position};

/// A pending hint, represented by its highest possible block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hint(Block);

impl Hint {
    pub fn new(highest: Block) -> Self {
        Self(highest)
    }

    pub fn is_normal(self) -> bool {
        use crate::Block::*;
        matches!(self.0, B1 | B2 | B3)
    }

    pub fn is_bonus(self) -> bool {
        !self.is_normal()
    }

    /// Yields the possible blocks from highest to lowest, up to three in total.
    pub fn candidates(self) -> impl Iterator<Item = Block> {
        std::iter::successors(Some(self.0), |block| {
            block.previous().filter(|&previous| previous >= Block::B6)
        })
        .take(3)
    }

    /// Chooses uniformly from the blocks shown in this hint.
    pub fn resolve(self, rng: &mut impl Rng) -> Block {
        self.candidates()
            .choose(rng)
            .expect("a hint always includes its highest block")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Corner {
    fn position(self) -> Position {
        match self {
            Self::TopLeft => (0, 0),
            Self::TopRight => (0, Board::COLS - 1),
            Self::BottomLeft => (Board::ROWS - 1, 0),
            Self::BottomRight => (Board::ROWS - 1, Board::COLS - 1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Start {
    Normal,
    /// Supply the block to place (one eighth of a personal best of at least 48).
    Boost {
        block: Block,
        corner: Corner,
    },
}

pub struct Game {
    board: Board,
    hint: Hint,
    moves: usize,
    ordinary_deck: Deck<Block, 12>,
    bonus_deck: Deck<bool, 21>,
    rng: StdRng,
}

impl Game {
    /// Deals nine blocks and prepares the first hint using the supplied seed.
    ///
    /// # Panics
    ///
    /// Panics if the boost block is outside the range 6 through 1536.
    pub fn new(seed: u64, start: Start) -> Self {
        use Block::*;

        let mut rng = StdRng::seed_from_u64(seed);
        let mut ordinary_deck: Deck<Block, 12> =
            Deck::new(std::array::from_fn(|i| [B1, B2, B3][i % 3]), &mut rng);
        let bonus_deck = Deck::new(std::array::from_fn(|i| i == 0), &mut rng);
        let mut board = Board::default();

        let ordinary_count = match start {
            Start::Normal => 9,
            Start::Boost { block, corner } => {
                assert!(
                    (B6..=B1536).contains(&block),
                    "Invalid boost block: {block:?}"
                );
                board = board.spawn(corner.position(), block);
                8
            }
        };

        let mut positions: [Position; Board::ROWS * Board::COLS] =
            std::array::from_fn(|i| (i / Board::COLS, i % Board::COLS));
        positions.shuffle(&mut rng);
        for position in positions
            .into_iter()
            .filter(move |&position| board.is_empty(position))
            .take(ordinary_count)
        {
            board = board.spawn(position, ordinary_deck.draw(&mut rng));
        }

        let hint = Hint::new(ordinary_deck.draw(&mut rng));
        Self {
            board,
            hint,
            moves: 0,
            ordinary_deck,
            bonus_deck,
            rng,
        }
    }

    pub fn board(&self) -> Board {
        self.board
    }

    pub fn hint(&self) -> Hint {
        self.hint
    }

    pub fn moves(&self) -> usize {
        self.moves
    }

    pub fn step(&mut self, direction: Direction) -> bool {
        todo!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Block::*;

    #[test]
    fn opening_and_hint_consume_only_ordinary_cards() {
        let boost = Start::Boost {
            block: B192,
            corner: Corner::TopLeft,
        };
        for (start, remaining) in [(Start::Normal, 2), (boost, 3)] {
            for seed in 0..32 {
                let mut game = Game::new(seed, start);
                let mut counts = [0; 3];
                let dealt = game.board.iter().flatten().copied().filter(|&b| b != B192);
                let rest = (0..remaining).map(|_| game.ordinary_deck.draw(&mut game.rng));
                for block in dealt.chain(game.hint.candidates()).chain(rest) {
                    match block {
                        B1 => counts[0] += 1,
                        B2 => counts[1] += 1,
                        B3 => counts[2] += 1,
                        _ => panic!("Unexpected ordinary block: {block:?}"),
                    }
                }
                assert_eq!(counts, [4, 4, 4]);

                let bonuses = (0..21)
                    .filter(|_| game.bonus_deck.draw(&mut game.rng))
                    .count();
                assert_eq!(bonuses, 1);
            }
        }
    }
}
