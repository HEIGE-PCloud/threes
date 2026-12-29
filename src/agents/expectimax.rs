//! Search one swipe at a time, observing the next hint before choosing again.
//! The current hint is exact. Future hints can use either the visible draw
//! history or a uniform baseline. Neither model reads the decks or RNG.

use std::num::NonZeroUsize;

use rayon::prelude::*;

use super::{Agent, CardCounter, Heuristic};
use crate::game::{Block, Board, BoardStatus, Direction, Hint, SpawnPositions};

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::Args)]
pub struct ExpectimaxConfig {
    /// Player swipes to search, including the current swipe.
    #[arg(long, default_value_t = Self::default().depth)]
    pub depth: NonZeroUsize,

    /// Split the first K swipes across Rayon workers. Zero keeps each search serial.
    #[arg(long, default_value_t = Self::default().parallel_depth)]
    pub parallel_depth: usize,

    /// Evaluate the board after the last spawn.
    #[arg(long, value_enum, default_value_t = Self::default().heuristic)]
    pub heuristic: Heuristic,

    /// Count visible cards from the opening deal to predict future hints.
    /// Otherwise assume independent, equally likely 1s, 2s and 3s.
    #[arg(long)]
    pub count_cards: bool,
}

impl Default for ExpectimaxConfig {
    fn default() -> Self {
        Self {
            depth: NonZeroUsize::new(2).unwrap(),
            parallel_depth: 0,
            heuristic: Heuristic::Balanced,
            count_cards: false,
        }
    }
}

/// When counting, call act once per turn starting with the opening deal.
pub struct ExpectimaxAgent {
    config: ExpectimaxConfig,
    counter: Option<CardCounter>,
}

impl Agent for ExpectimaxAgent {
    type Config = ExpectimaxConfig;

    fn new(_: u64, config: &Self::Config) -> Self {
        Self {
            config: *config,
            counter: None,
        }
    }

    fn act(&mut self, board: Board, hint: Hint) -> Direction {
        if self.config.count_cards {
            self.counter = Some(match self.counter {
                None => CardCounter::from_opening(board, hint),
                Some(counter) => counter.after_move(board, hint),
            });
        }
        self.best_move(board, hint, self.config.depth.get()).0
    }
}

// Field order defines our priorities. Prefer surviving the search horizon
// (including a win), then winning, then the expected heuristic value.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
struct Value {
    survival: f64,
    win: f64,
    heuristic: f64,
}

impl Value {
    const WON: Self = Self {
        survival: 1.0,
        win: 1.0,
        heuristic: 0.0,
    };

    fn mean(values: impl Iterator<Item = Self>) -> Self {
        Self::weighted_mean(values.map(|value| (1, value)))
    }

    fn weighted_mean(values: impl Iterator<Item = (u32, Self)>) -> Self {
        let mut survival = 0.0;
        let mut win = 0.0;
        let mut heuristic = 0.0;
        let mut count = 0;
        for (weight, value) in values {
            survival += f64::from(weight) * value.survival;
            win += f64::from(weight) * value.win;
            heuristic += f64::from(weight) * value.heuristic;
            count += weight;
        }
        debug_assert!(count > 0);
        let n = f64::from(count);
        Self {
            survival: survival / n,
            win: win / n,
            heuristic: heuristic / n,
        }
    }
}

// Indexed parallel collection preserves the input order for tie-breaking and
// floating-point sums. Below the cutoff, stream results without allocating.
fn map_branches<T: Send, R: Send>(
    parallel: bool,
    branches: impl Iterator<Item = T>,
    evaluate: impl Fn(T) -> R + Send + Sync,
) -> impl Iterator<Item = R> {
    if !parallel {
        return rayon::iter::Either::Left(branches.map(evaluate));
    }
    let inputs: Vec<_> = branches.collect();
    let results: Vec<_> = inputs.into_par_iter().map(evaluate).collect();
    rayon::iter::Either::Right(results.into_iter())
}

impl ExpectimaxAgent {
    // Directions, spawns and the following hint all belong to the same swipe.
    fn split_swipe(&self, remaining_after_swipe: usize) -> bool {
        let swipe = self
            .config
            .depth
            .get()
            .saturating_sub(remaining_after_swipe);
        (1..=self.config.parallel_depth).contains(&swipe)
    }

    /// MAX node. Like deterministic greedy, prefer the last direction on ties.
    fn best_move(&self, board: Board, hint: Hint, depth: usize) -> (Direction, Value) {
        let remaining = depth - 1;
        let mut moves = [None; Direction::ALL.len()];
        for (slot, direction) in moves.iter_mut().zip(Direction::ALL.into_iter().rev()) {
            let (after, positions) = board.swipe_with_positions(direction);
            if after == board {
                continue;
            }
            // Take an immediate win before scheduling any subtrees.
            if after.is_won() {
                return (direction, Value::WON);
            }
            *slot = Some((direction, after, positions));
        }

        let legal = moves.into_iter().flatten();
        let scores = map_branches(
            self.split_swipe(remaining),
            legal,
            |(direction, after, positions)| {
                (
                    direction,
                    self.expected_spawn(after, positions, hint, remaining),
                )
            },
        );
        let mut best = None;
        for (direction, value) in scores {
            if best.is_none_or(|(_, previous)| value > previous) {
                best = Some((direction, value));
            }
        }
        best.expect("an in-progress board has at least one legal swipe")
    }

    /// Chance node. Each eligible edge and each displayed card are independent.
    fn expected_spawn(
        &self,
        after: Board,
        positions: SpawnPositions,
        hint: Hint,
        remaining: usize,
    ) -> Value {
        let fills_board = after.empty_positions().count() == 1;
        let outcomes = positions.into_iter().flatten().flat_map(|position| {
            hint.candidates()
                .map(move |block| after.spawn(position, block))
        });
        Value::mean(map_branches(
            self.split_swipe(remaining),
            outcomes,
            |next| {
                // A spawned board with an empty cell always has a legal swipe.
                let lost = fills_board && next.board_status() == BoardStatus::Lost;
                if lost || remaining == 0 {
                    return Value {
                        survival: if lost { 0.0 } else { 1.0 },
                        win: 0.0,
                        heuristic: self.config.heuristic.evaluate(&next) as f64,
                    };
                }

                self.expected_hint(next, remaining)
            },
        ))
    }

    // The player can choose a different response to each revealed hint.
    fn expected_hint(&self, board: Board, remaining: usize) -> Value {
        let parallel = self.split_swipe(remaining);
        let Some(counter) = self.counter else {
            let blocks = [Block::B1, Block::B2, Block::B3].into_iter();
            return Value::mean(map_branches(parallel, blocks, |block| {
                self.best_move(board, Hint::new(block), remaining).1
            }));
        };

        // Common denominator, so the integer numerators are exact weights.
        Value::weighted_mean(map_branches(
            parallel,
            counter.next_hints(board),
            |outcome| {
                let branch = Self {
                    config: self.config,
                    counter: Some(counter.after_move(board, outcome.hint)),
                };
                let (_, value) = branch.best_move(board, outcome.hint, remaining);
                (outcome.numerator, value)
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board;

    #[test]
    fn parallel_depth_counts_swipes_from_the_root() {
        let mut config = ExpectimaxConfig {
            depth: NonZeroUsize::new(4).unwrap(),
            ..Default::default()
        };
        assert_eq!(config.parallel_depth, 0);
        for (k, expected) in [
            (0, [false; 4]),
            (1, [true, false, false, false]),
            (2, [true, true, false, false]),
            (5, [true; 4]),
        ] {
            config.parallel_depth = k;
            let agent = ExpectimaxAgent::new(0, &config);
            assert_eq!(
                [3, 2, 1, 0].map(|remaining| agent.split_swipe(remaining)),
                expected
            );
        }
    }

    #[test]
    fn parallel_search_preserves_bonus_values() {
        let board = board![
             _,  6, 12,  _;
            12, 24, 48,  3;
             6, 96, 24, 12;
             1, 12, 48, 24;
        ];
        let hint = Hint::new(Block::B24);
        let mut agent = ExpectimaxAgent::new(0, &ExpectimaxConfig::default());
        let serial = agent.best_move(board, hint, 2);
        for k in [1, 2, 3] {
            agent.config.parallel_depth = k;
            assert_eq!(agent.best_move(board, hint, 2), serial);
        }
    }

    #[test]
    fn second_swipe_can_depend_on_the_revealed_hint() {
        let board = board![
             _,  6, 12,  _;
            12, 24, 48,  3;
             6, 96, 24, 12;
             1, 12, 48, 24;
        ];
        let agent = ExpectimaxAgent::new(0, &ExpectimaxConfig::default());
        let (after, positions) = board.swipe_with_positions(Direction::Right);
        let next = after.spawn((0, 0), Block::B2);
        // Top row is now [2, _, 6, 12]. Each hint has a different sole safe
        // move, so committing to a direction before seeing it would only
        // survive 1/3 of the time.
        for (block, direction) in [
            (Block::B1, Direction::Right),
            (Block::B2, Direction::Up),
            (Block::B3, Direction::Left),
        ] {
            assert_eq!(agent.best_move(next, Hint::new(block), 1).0, direction);
        }
        let value = agent.expected_spawn(after, positions, Hint::new(Block::B2), 1);
        assert_eq!(value.survival, 1.0);
    }

    #[test]
    fn averages_all_eligible_positions_and_bonus_candidates() {
        let board = board![
            _, 96, _, _;
            _,  6, _, _;
            _,  _, _, _;
            _,  _, _, _;
        ];
        let agent = ExpectimaxAgent::new(
            0,
            &ExpectimaxConfig {
                heuristic: Heuristic::SnakeLinear,
                ..Default::default()
            },
        );
        let (after, positions) = board.swipe_with_positions(Direction::Left);
        let value = agent.expected_spawn(after, positions, Hint::new(Block::B24), 0);
        // Two positions with weights 12 and 11. Cards 6, 12 and 24 average 14.
        assert_eq!(value.heuristic, 96.0 * 15.0 + 6.0 * 8.0 + 11.5 * 14.0);
    }

    #[test]
    fn counted_search_draws_without_replacement_in_each_branch() {
        let opening = board![
            1, 1, 1, 1;
            2, 2, 2, 3;
           48, _, _, _;
            _, _, _, _;
        ];
        let mut agent = ExpectimaxAgent::new(
            0,
            &ExpectimaxConfig {
                count_cards: true,
                heuristic: Heuristic::Score,
                ..Default::default()
            },
        );
        agent.act(opening, Hint::new(Block::B3));
        let original = agent.counter;
        // Remaining cards are 2, 3, 3. With an isolated 48 the first spawn
        // contributes 2 points on average (2/3 chance of a 3).
        let board = Board::default().spawn((0, 0), Block::B48);
        let base = f64::from(board.score());
        assert_eq!(agent.expected_hint(board, 1).heuristic, base + 2.0);
        // Two more swipes after the first draw. The third can merge two
        // adjacent 3s if and only if the first two draws are both 3s (1/3).
        // Total contribution is 6 from the deck and 3/3 from that merge.
        assert_eq!(agent.expected_hint(board, 3).heuristic, base + 7.0);
        assert_eq!(agent.counter, original);
    }

    #[test]
    fn a_losing_spawn_ends_the_branch_before_the_next_decision() {
        let after = board![
            _,  2,  6, 12;
           12, 24, 48,  3;
            6, 96, 24, 12;
            1, 12, 48, 24;
        ];
        let agent = ExpectimaxAgent::new(0, &ExpectimaxConfig::default());
        let value = agent.expected_spawn(
            after,
            [Some((0, 0)), None, None, None],
            Hint::new(Block::B2),
            2,
        );
        assert_eq!(value.survival, 0.0);
    }
}
