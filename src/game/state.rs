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
//! 1. Apply `Board::swipe_with_positions`. If there are no eligible positions,
//!    stop without changing the board, hint, decks, move count, or RNG.
//! 2. Choose uniformly among rows (horizontal swipe) or columns (vertical
//!    swipe) where a block moved or merged. An empty edge cell alone does
//!    not qualify a line.
//! 3. Resolve the pending hint and place the block on the opposite edge of
//!    the chosen line. A merge during this swipe cannot change the values
//!    offered by the current hint.
//! 4. Count the successful move. If play continues, prepare the next hint
//!    using the updated board and count.

use rand::{
    Rng, SeedableRng,
    rngs::StdRng,
    seq::{IteratorRandom, SliceRandom},
};

use super::{Block, Board, BoardStatus, Deck, Direction, Position};

pub(crate) const ORDINARY: [Block; 3] = [Block::B1, Block::B2, Block::B3];
pub(crate) const COPIES: usize = 4;
pub(crate) const BONUS_START: usize = 22;
pub(crate) const BONUS_PERIOD: usize = 21;

/// A pending hint, represented by its highest possible block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hint(Block);

impl Hint {
    pub fn new(highest: Block) -> Self {
        Self(highest)
    }

    pub fn is_normal(self) -> bool {
        use Block::*;
        matches!(self.0, B1 | B2 | B3)
    }

    pub(crate) fn ordinary_block(self) -> Option<Block> {
        self.is_normal().then_some(self.0)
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

    /// Each displayed bonus window has equal probability. A window is
    /// identified by its highest card, capped at one eighth of the maximum.
    pub(crate) fn bonus_windows(largest: Block) -> impl Iterator<Item = Self> + Clone {
        let limit = largest
            .previous()
            .and_then(Block::previous)
            .and_then(Block::previous)
            .filter(|&top| top >= Block::B6);
        // There is a single short window for 48 or 96.
        std::iter::successors(limit, |top| top.previous().filter(|&b| b >= Block::B24))
            .map(Self::new)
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
    ordinary_deck: Deck<Block, { COPIES * ORDINARY.len() }>,
    bonus_deck: Deck<bool, BONUS_PERIOD>,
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
        let mut ordinary_deck = Deck::new(
            std::array::from_fn(|i| ORDINARY[i % ORDINARY.len()]),
            &mut rng,
        );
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

    /// Returns the resulting board status and whether the swipe took effect.
    /// A move that ends the game still counts. A blocked swipe or a swipe
    /// after the game ends leaves all state unchanged.
    pub fn step(&mut self, direction: Direction) -> (BoardStatus, bool) {
        // A winning board can still have legal swipes. A lost board has none.
        if self.board.is_won() {
            return (BoardStatus::Won, false);
        }

        let (board, positions) = self.board.swipe_with_positions(direction);
        let Some(position) = positions.into_iter().flatten().choose(&mut self.rng) else {
            return (self.board.board_status(), false);
        };

        let block = self.hint.resolve(&mut self.rng);
        self.board = board.spawn(position, block);
        self.moves += 1;

        let status = self.board.board_status();
        if status.is_in_progress() {
            self.hint = self.draw_hint();
        }
        (status, true)
    }

    fn draw_hint(&mut self) -> Hint {
        // Spend the bonus draw even when the largest block is still below 48.
        if self.moves >= BONUS_START
            && self.bonus_deck.draw(&mut self.rng)
            && let Some(hint) = self.draw_bonus_hint()
        {
            return hint;
        }
        Hint::new(self.ordinary_deck.draw(&mut self.rng))
    }

    fn draw_bonus_hint(&mut self) -> Option<Hint> {
        Hint::bonus_windows(self.board.largest_block()?).choose(&mut self.rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board;
    use Block::*;
    use Direction::*;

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

    #[test]
    fn blocked_swipe_preserves_the_pending_bonus_decks_and_rng() {
        let mut game = Game::new(42, Start::Normal);
        let mut control = Game::new(42, Start::Normal);
        let board = Board::default().spawn((0, 0), B768);
        game.board = board;
        game.hint = Hint::new(B96);
        game.moves = 22;

        assert_eq!(game.step(Left), (BoardStatus::InProgress, false));
        assert_eq!(game.board, board);
        assert_eq!(game.moves, 22);
        assert_eq!(game.hint, Hint::new(B96));
        assert_eq!(game.rng.next_u64(), control.rng.next_u64());
        for _ in 0..21 {
            assert_eq!(
                game.bonus_deck.draw(&mut game.rng),
                control.bonus_deck.draw(&mut control.rng)
            );
            assert_eq!(
                game.ordinary_deck.draw(&mut game.rng),
                control.ordinary_deck.draw(&mut control.rng)
            );
        }
    }

    #[test]
    fn move_22_can_unlock_a_bonus_for_move_23() {
        let mut game = Game::new(42, Start::Normal);
        game.moves = 20;
        game.bonus_deck = Deck::new([true; 21], &mut game.rng);
        game.board = Board::default().spawn((0, 1), B48);
        assert_eq!(game.step(Left), (BoardStatus::InProgress, true));
        assert!(game.hint.is_normal());

        // The merge reaches 48. The current hint still supplies the incoming 2.
        game.board = board![
            24, 24, _, _;
             _,  _, _, _;
             _,  _, _, _;
             _,  _, _, _;
        ];
        game.hint = Hint::new(B2);
        assert_eq!(game.step(Left), (BoardStatus::InProgress, true));
        assert_eq!(
            game.board,
            board![
                48, _, _, 2;
                 _, _, _, _;
                 _, _, _, _;
                 _, _, _, _;
            ]
        );
        assert_eq!(game.moves, 22);
        assert_eq!(game.hint, Hint::new(B6));
    }

    #[test]
    fn a_bonus_draw_below_48_is_spent_and_falls_back_to_an_ordinary_card() {
        let mut game = Game::new(42, Start::Normal);
        let mut control = Game::new(42, Start::Normal);
        game.moves = 21;
        // Advance both decks to the single bonus opportunity in this cycle.
        while !control.bonus_deck.draw(&mut control.rng) {
            assert!(!game.bonus_deck.draw(&mut game.rng));
        }
        game.board = Board::default().spawn((0, 1), B24);
        assert_eq!(game.step(Left), (BoardStatus::InProgress, true));
        assert_eq!(
            game.hint,
            Hint::new(control.ordinary_deck.draw(&mut control.rng))
        );
        for _ in 0..21 {
            assert_eq!(
                game.bonus_deck.draw(&mut game.rng),
                control.bonus_deck.draw(&mut control.rng)
            );
        }
    }

    #[test]
    fn bonus_hints_leave_the_ordinary_deck_untouched() {
        let mut game = Game::new(42, Start::Normal);
        let mut control = Game::new(42, Start::Normal);
        game.moves = 21;
        game.bonus_deck = Deck::new([true; 21], &mut game.rng);
        game.board = Board::default().spawn((0, 1), B96);

        assert_eq!(game.step(Left), (BoardStatus::InProgress, true));
        assert_eq!(game.hint, Hint::new(B12));
        game.bonus_deck = Deck::new([false; 21], &mut game.rng);
        assert_eq!(game.step(Right), (BoardStatus::InProgress, true));
        assert!(matches!(game.board.iter().next(), Some(Some(B6 | B12))));
        assert_eq!(
            game.hint,
            Hint::new(control.ordinary_deck.draw(&mut control.rng))
        );
    }

    #[test]
    fn a_high_board_selects_only_complete_bonus_windows() {
        let mut game = Game::new(42, Start::Normal);
        game.board = Board::default().spawn((0, 0), B768);
        let draws: [_; 100] = std::array::from_fn(|_| game.draw_bonus_hint().unwrap());
        let windows = [Hint::new(B24), Hint::new(B48), Hint::new(B96)];
        assert!(draws.iter().all(|hint| windows.contains(hint)));
        assert!(windows.iter().all(|hint| draws.contains(hint)));
    }

    #[test]
    fn winning_swipe_counts_and_ends_play_even_if_tiles_can_still_move() {
        let mut game = Game::new(42, Start::Normal);
        game.board = Board::default().spawn((0, 0), B6144).spawn((0, 1), B6144);
        game.hint = Hint::new(B2);
        assert_eq!(game.step(Left), (BoardStatus::Won, true));
        let won = game.board;
        assert_eq!(won.board_status(), BoardStatus::Won);
        assert!(won.contains(B2));
        assert_eq!(game.step(Down), (BoardStatus::Won, false));
        assert_eq!(game.board, won);
        assert_eq!(game.moves, 1);
        assert_eq!(game.hint, Hint::new(B2));
    }

    #[test]
    fn losing_swipe_counts_but_does_not_draw_another_hint() {
        let mut game = Game::new(42, Start::Normal);
        game.board = board![
            _, 3, 6, 3;
            6, 3, 6, 3;
            3, 6, 3, 6;
            6, 3, 6, 3;
        ];
        game.hint = Hint::new(B1);
        game.ordinary_deck = Deck::new([B2; 12], &mut game.rng);
        assert_eq!(game.step(Left), (BoardStatus::Lost, true));
        assert_eq!(game.board.board_status(), BoardStatus::Lost);
        assert_eq!(game.step(Right), (BoardStatus::Lost, false));
        assert_eq!(game.moves, 1);
        assert_eq!(game.hint, Hint::new(B1));
    }
}
