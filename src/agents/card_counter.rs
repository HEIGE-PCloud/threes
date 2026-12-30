use crate::game::{BONUS_PERIOD, BONUS_START, Block, Board, COPIES, Hint, ORDINARY};

/// Information available to a player who has seen every hint since the deal.
/// The pending hint has already been drawn. Copies are independent search branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CardCounter {
    ordinary: [u8; 3],
    moves: usize,
    // Possible positions of the one bonus in this cycle. Zero once seen.
    bonus_slots: u8,
}

/// Exact probability of a displayed hint, before resolving its candidates.
/// All outcomes from the same draw share a denominator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HintProbability {
    pub hint: Hint,
    pub numerator: u32,
    pub denominator: u32,
}

impl CardCounter {
    /// Count the opening deal and the visible first hint. A boost is not a draw.
    /// Returns `None` if the board and hint cannot be an opening deal.
    pub fn from_opening(board: Board, hint: Hint) -> Option<Self> {
        let hint = hint.ordinary_block()?;
        if board.iter().flatten().count() != 9 {
            return None;
        }
        let mut counter = Self {
            ordinary: [COPIES as u8; 3],
            moves: 0,
            bonus_slots: BONUS_PERIOD as u8,
        };
        let mut boosted = false;
        for (index, &cell) in board.iter().enumerate() {
            let Some(block) = cell else { continue };
            if block <= Block::B3 {
                counter.take_ordinary(block)?;
            } else {
                let (row, col) = (index / Board::COLS, index % Board::COLS);
                let corner =
                    (row == 0 || row == Board::ROWS - 1) && (col == 0 || col == Board::COLS - 1);
                if boosted || !corner || block > Block::B1536 {
                    return None;
                }
                boosted = true;
            }
        }
        counter.take_ordinary(hint)?;
        Some(counter)
    }

    fn take_ordinary(&mut self, block: Block) -> Option<()> {
        let count = &mut self.ordinary[block as usize];
        *count = count.checked_sub(1)?;
        if self.ordinary == [0; 3] {
            self.ordinary = [COPIES as u8; 3];
        }
        Some(())
    }

    /// Advance once per successful swipe that reveals a new hint.
    /// Only the opening board is counted as ordinary cards. Later boards
    /// contain merges, so only the new hint tells us which card was drawn.
    #[must_use]
    pub fn after_move(self, board: Board, hint: Hint) -> Self {
        self.after_move_max(board.largest_block(), hint)
    }

    // Packed search already knows the maximum. Share the posterior and the
    // probability law without converting simulated boards back to Board.
    pub(super) fn after_move_max(mut self, largest: Option<Block>, hint: Hint) -> Self {
        self.moves += 1;
        if let Some(block) = hint.ordinary_block() {
            self.take_ordinary(block)
                .expect("ordinary card already exhausted");
        }
        if self.moves >= BONUS_START {
            if (self.moves - BONUS_START + 1).is_multiple_of(BONUS_PERIOD) {
                self.bonus_slots = BONUS_PERIOD as u8;
            } else if hint.is_bonus() {
                self.bonus_slots = 0;
            } else if self.bonus_slots > 0 && largest >= Some(Block::B48) {
                // Below 48 an ordinary hint tells us nothing, so skip it.
                self.bonus_slots -= 1;
            }
        }
        self
    }

    /// Predict the next hint from the board *after* the current spawn.
    /// Call only for a continuing game, before observing the new hint.
    pub fn next_hints(self, board: Board) -> impl Iterator<Item = HintProbability> {
        self.next_hints_max(board.largest_block())
    }

    pub(super) fn next_hints_max(
        self,
        largest: Option<Block>,
    ) -> impl Iterator<Item = HintProbability> {
        let largest = if self.moves + 1 >= BONUS_START && self.bonus_slots > 0 {
            largest
        } else {
            None
        };
        let windows = largest.into_iter().flat_map(Hint::bonus_windows);
        let n = windows.clone().count() as u32;
        let total: u32 = self.ordinary.into_iter().map(u32::from).sum();

        // With s possible slots the bonus has probability 1/s, divided
        // equally over n windows. Ordinary draws split the remaining mass
        // in proportion to their counts. Use one integer denominator.
        let ordinary_weight = if n == 0 {
            1
        } else {
            (u32::from(self.bonus_slots) - 1) * n
        };
        let denominator = (ordinary_weight + n) * total;
        let normal = ORDINARY
            .into_iter()
            .zip(self.ordinary)
            .filter_map(move |(block, count)| {
                let numerator = ordinary_weight * u32::from(count);
                (numerator > 0).then_some(HintProbability {
                    hint: Hint::new(block),
                    numerator,
                    denominator,
                })
            });
        normal.chain(windows.map(move |hint| HintProbability {
            hint,
            numerator: total,
            denominator,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Corner, Direction, Game, Start, board};
    use Block::*;

    fn check(counter: CardCounter, largest: Block, expected: &[(Block, u32, u32)]) {
        let board = Board::default().spawn((0, 0), largest);
        let draws: Vec<_> = counter.next_hints(board).collect();
        assert_eq!(draws.len(), expected.len());
        for &(top, numerator, denominator) in expected {
            let draw = draws.iter().find(|d| d.hint == Hint::new(top)).unwrap();
            assert_eq!(
                draw.numerator * denominator,
                numerator * draw.denominator,
                "{top:?}"
            );
        }
        assert!(
            draws
                .iter()
                .all(|d| d.numerator > 0 && d.denominator == draws[0].denominator)
        );
        assert_eq!(
            draws.iter().map(|d| d.numerator).sum::<u32>(),
            draws[0].denominator
        );
    }

    #[test]
    fn live_deal_must_fit_the_opening_deck_and_boost_rules() {
        let normal = board![
            1, 1, 1, 1;
            2, 2, 2, 3;
            3, _, _, _;
            _, _, _, _;
        ];
        assert!(CardCounter::from_opening(normal, Hint::new(B2)).is_some());
        // A fifth 1 or a bonus hint is impossible on the opening deal.
        assert!(CardCounter::from_opening(normal, Hint::new(B1)).is_none());
        assert!(CardCounter::from_opening(normal, Hint::new(B6)).is_none());
        let merged = board![
            1, 1, 1, 1;
            2, 2, 2, 3;
            6, _, _, _;
            _, _, _, _;
        ];
        assert!(CardCounter::from_opening(merged, Hint::new(B2)).is_none());
        let boosted = board![
            1, 1, 1, 1;
            2, 2, 2, 3;
            _, _, _, _;
            6, _, _, _;
        ];
        assert!(CardCounter::from_opening(boosted, Hint::new(B2)).is_some());
    }

    #[test]
    fn counts_the_deal_and_pending_hint_then_reshuffles() {
        let opening = board![
            1, 1, 1, 1;
            2, 2, 2, 3;
            3, _, _, _;
            _, _, _, _;
        ];
        let count = CardCounter::from_opening(opening, Hint::new(B2)).unwrap();
        check(count, B3, &[(B3, 1, 1)]);
        let count = count.after_move(opening, Hint::new(B3));
        check(count, B3, &[(B3, 1, 1)]);
        let count = count.after_move(opening, Hint::new(B3));
        check(count, B3, &[(B1, 1, 3), (B2, 1, 3), (B3, 1, 3)]);
    }

    #[test]
    fn distinguishes_bonus_windows_from_their_overlapping_candidates() {
        let count = CardCounter {
            moves: 20,
            ordinary: [2, 1, 1],
            bonus_slots: 21,
        };
        check(count, B768, &[(B1, 1, 2), (B2, 1, 4), (B3, 1, 4)]);
        let board = Board::default().spawn((0, 0), B768);
        let count = count.after_move(board, Hint::new(B3));
        check(
            count,
            B768,
            &[
                (B1, 40, 63),
                (B2, 20, 63),
                (B24, 1, 63),
                (B48, 1, 63),
                (B96, 1, 63),
            ],
        );
        let bonus = count.after_move(board, Hint::new(B48));
        check(bonus, B768, &[(B1, 2, 3), (B2, 1, 3)]);
        let ordinary = count.after_move(board, Hint::new(B2));
        check(
            ordinary,
            B768,
            &[(B1, 19, 20), (B24, 1, 60), (B48, 1, 60), (B96, 1, 60)],
        );
    }

    #[test]
    fn below_48_only_the_cycle_clock_advances_for_bonuses() {
        let count = CardCounter {
            moves: 21,
            ordinary: [2, 0, 0],
            bonus_slots: 21,
        };
        check(count, B24, &[(B1, 1, 1)]);
        let count = count.after_move(Board::default().spawn((0, 0), B24), Hint::new(B1));
        check(count, B48, &[(B1, 20, 21), (B6, 1, 21)]);
    }

    #[test]
    fn forced_bonus_at_cycle_end_can_be_followed_by_another() {
        let count = CardCounter {
            moves: 41,
            ordinary: [0, 0, 2],
            bonus_slots: 1,
        };
        let board = Board::default().spawn((0, 0), B96);
        check(count, B96, &[(B12, 1, 1)]);
        let count = count.after_move(board, Hint::new(B12));
        check(count, B96, &[(B3, 20, 21), (B12, 1, 21)]);
        let count = count.after_move(board, Hint::new(B12));
        check(count, B96, &[(B3, 1, 1)]);
    }

    #[test]
    fn every_observed_hint_is_possible_in_normal_and_boosted_games() {
        let boost = Start::Boost {
            block: B768,
            corner: Corner::TopLeft,
        };
        for start in [Start::Normal, boost] {
            for seed in 0..16 {
                let mut game = Game::new(seed, start);
                let mut count = CardCounter::from_opening(game.board(), game.hint()).unwrap();
                assert_eq!(
                    count.ordinary.iter().sum::<u8>(),
                    if start == Start::Normal { 2 } else { 3 }
                );
                for direction in Direction::ALL.into_iter().cycle() {
                    let (status, moved) = game.step(direction);
                    if status.is_terminal() {
                        break;
                    }
                    if !moved {
                        continue;
                    }
                    assert!(
                        count
                            .next_hints(game.board())
                            .any(|d| d.hint == game.hint())
                    );
                    count = count.after_move(game.board(), game.hint());
                }
            }
        }
    }
}
