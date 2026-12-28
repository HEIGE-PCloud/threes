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
//! one boost block. Then draw the first hint from the ordinary deck. On a
//! standard start this leaves two cards in the deck and one in the hint.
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

use rand::{Rng, rngs::StdRng, seq::IteratorRandom};

use crate::{Block, Board, Deck};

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

pub struct Game {
    board: Board,
    ordinary_deck: Deck<Block, 12>,
    bonus_deck: Deck<bool, 21>,
    rng: StdRng,
}

impl Game {
    pub fn new() -> Self {
        todo!()
    }
}
