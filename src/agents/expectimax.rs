//! Search one swipe at a time, observing the next hint before choosing again.
//! The current hint is exact. Future hints can use either the visible draw
//! history or a uniform baseline. Neither model reads the decks or RNG.

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use dashmap::DashMap;
use rayon::prelude::*;
use scc::{Guard, TreeIndex};

use super::{Agent, CardCounter, Heuristic};
use crate::game::{Block, Board, BoardStatus, Direction, Hint, SpawnPositions};

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::Args)]
pub struct ExpectimaxConfig {
    /// Player swipes to search, including the current swipe.
    #[arg(long, default_value_t = Self::default().depth)]
    pub depth: NonZeroUsize,

    /// Search depths 1 through --depth, keeping the last completed move.
    #[arg(long)]
    pub iterative_deepening: bool,

    /// Soft budget per move in milliseconds. Enables iterative deepening up to --depth.
    #[arg(long)]
    pub time_ms: Option<NonZeroU64>,

    /// Split the first K swipes across Rayon workers. Zero keeps each search serial.
    #[arg(long, default_value_t = Self::default().parallel_depth)]
    pub parallel_depth: usize,

    /// Cache positions without a size limit. Discard sums the live board has reached.
    #[arg(long)]
    pub cache: bool,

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
            iterative_deepening: false,
            time_ms: None,
            parallel_depth: 0,
            cache: false,
            heuristic: Heuristic::Balanced,
            count_cards: false,
        }
    }
}

/// Call act once per turn. Counting requires a recognizable opening deal
/// and a continuous sequence of hints. Otherwise use uniform future hints.
pub struct ExpectimaxAgent {
    evaluator: Option<Arc<dyn LeafEvaluator>>,
    config: ExpectimaxConfig,
    counter: Option<CardCounter>,
    table: Option<TranspositionTable>,
    last_completed_depth: usize,
}

impl Agent for ExpectimaxAgent {
    type Config = ExpectimaxConfig;

    fn new(_: u64, config: &Self::Config) -> Self {
        Self {
            evaluator: None,
            config: *config,
            counter: None,
            table: config.cache.then(TranspositionTable::default),
            last_completed_depth: 0,
        }
    }

    fn act(&mut self, board: Board, hint: Hint) -> Direction {
        let deadline = self
            .config
            .time_ms
            .and_then(|ms| Instant::now().checked_add(Duration::from_millis(ms.get())));
        if self.config.count_cards {
            self.counter = match self.counter {
                None => CardCounter::from_opening(board, hint),
                Some(counter) => counter
                    .next_hints(board)
                    .any(|draw| draw.hint == hint)
                    .then(|| counter.after_move(board, hint)),
            };
            // Once the history is unknown, later boards aren't fresh deals.
            if self.counter.is_none() {
                self.config.count_cards = false;
            }
        }
        if let Some(table) = &mut self.table {
            table.evict_through(board.block_sum());
        }
        let (direction, depth) = self.search().choose(board, hint, deadline);
        self.last_completed_depth = depth;
        direction
    }
}

/// Evaluate a spawned board before revealing the next hint. The counter
/// already includes the consumed hint. Scores are averaged across chance
/// outcomes, with terminal losses on the same scale as continuing boards.
pub trait LeafEvaluator: Send + Sync {
    fn evaluate(&self, board: Board, counter: Option<CardCounter>, lost: bool) -> f64;
}

impl ExpectimaxAgent {
    /// Each agent owns a fresh cache tied to one frozen evaluator.
    pub fn with_evaluator(config: &ExpectimaxConfig, evaluator: Arc<dyn LeafEvaluator>) -> Self {
        Self {
            evaluator: Some(evaluator),
            ..Self::new(0, config)
        }
    }

    /// Visible draw history after the most recent act, if known.
    pub fn counter(&self) -> Option<CardCounter> {
        self.counter
    }

    /// Deepest iteration completed by the previous act, or zero before the first move.
    pub fn last_completed_depth(&self) -> usize {
        self.last_completed_depth
    }

    fn search(&self) -> Search<'_> {
        Search {
            evaluator: self.evaluator.as_deref(),
            config: self.config,
            counter: self.counter,
            table: self.table.as_ref(),
            deadline: None,
        }
    }
}

struct Search<'a> {
    evaluator: Option<&'a dyn LeafEvaluator>,
    config: ExpectimaxConfig,
    counter: Option<CardCounter>,
    table: Option<&'a TranspositionTable>,
    deadline: Option<Instant>,
}

// After spawning, the previous hint is consumed and the next one hasn't
// been drawn. All futures depend only on these fields for a fixed heuristic.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Position {
    board: u64,
    counter: Option<CardCounter>,
    remaining: usize,
}

impl Position {
    fn new(board: Board, counter: Option<CardCounter>, remaining: usize) -> Self {
        // One nibble per cell. Zero is empty, and the 15 blocks are 1..=15.
        const {
            assert!(Board::ROWS * Board::COLS <= 16);
            assert!(Block::B12288 as u8 == 14);
        }
        let board = board.iter().fold(0_u64, |bits, cell| {
            (bits << 4) | cell.map_or(0, |block| block as u64 + 1)
        });
        Self {
            board,
            counter,
            remaining,
        }
    }
}

#[derive(Default)]
struct TranspositionTable {
    // Tree snapshots share the same mutable bucket even across leaf splits.
    by_sum: TreeIndex<i32, Arc<DashMap<Position, Value>>>,
    #[cfg(test)]
    hits: AtomicUsize,
}

impl TranspositionTable {
    // Each spawn increases the sum. Only the live turn can retire positions.
    fn evict_through(&mut self, sum: i32) {
        self.by_sum.remove_range_sync(..=sum);
    }

    fn get_or_compute(
        &self,
        board: Board,
        counter: Option<CardCounter>,
        remaining: usize,
        compute: impl FnOnce() -> Option<Value>,
    ) -> Option<Value> {
        let position = Position::new(board, counter, remaining);
        let sum = board.block_sum();
        // The epoch guard pins the tree snapshot without locking it. Drop the
        // DashMap read guard before searching any children.
        let guard = Guard::new();
        let bucket = self.by_sum.peek(&sum, &guard);
        if let Some(value) = bucket.and_then(|b| b.get(&position)) {
            #[cfg(test)]
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(*value);
        }

        let value = compute()?;
        let bucket = bucket.unwrap_or_else(|| {
            // Another worker may have created this sum during the search.
            // Buckets are only removed between turns, so either insert wins.
            let _ = self.by_sum.insert_sync(sum, Arc::default());
            self.by_sum
                .peek(&sum, &guard)
                .expect("sum bucket was inserted")
        });
        bucket.entry(position).or_insert(value);
        Some(value)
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

    fn mean(values: impl Iterator<Item = Option<Self>>) -> Option<Self> {
        Self::weighted_mean(values.map(|value| Some((1, value?))))
    }

    fn weighted_mean(values: impl Iterator<Item = Option<(u32, Self)>>) -> Option<Self> {
        let mut survival = 0.0;
        let mut win = 0.0;
        let mut heuristic = 0.0;
        let mut count = 0;
        for outcome in values {
            let (weight, value) = outcome?;
            survival += f64::from(weight) * value.survival;
            win += f64::from(weight) * value.win;
            heuristic += f64::from(weight) * value.heuristic;
            count += weight;
        }
        debug_assert!(count > 0);
        let n = f64::from(count);
        Some(Self {
            survival: survival / n,
            win: win / n,
            heuristic: heuristic / n,
        })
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

impl Search<'_> {
    fn choose(mut self, board: Board, hint: Hint, deadline: Option<Instant>) -> (Direction, usize) {
        let limit = self.config.depth.get();
        let iterative = self.config.iterative_deepening || deadline.is_some();
        let first = if iterative { 1 } else { limit };
        let mut completed = None;
        for depth in first..=limit {
            // The first iteration always finishes, even if setup used the budget.
            if completed.is_some() {
                self.deadline = deadline;
                if self.expired() {
                    break;
                }
            }
            // Rayon splitting is relative to this iteration's root.
            self.config.depth = NonZeroUsize::new(depth).unwrap();
            let Some((direction, value)) = self.best_move(board, hint, depth) else {
                break;
            };
            completed = Some((direction, depth));
            if depth == 1 && value == Value::WON {
                break;
            }
        }
        completed.expect("the first iteration is untimed")
    }

    fn expired(&self) -> bool {
        self.deadline.is_some_and(|end| Instant::now() >= end)
    }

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
    fn best_move(&self, board: Board, hint: Hint, depth: usize) -> Option<(Direction, Value)> {
        if self.expired() {
            return None;
        }
        let remaining = depth - 1;
        let mut moves = [None; Direction::ALL.len()];
        for (slot, direction) in moves.iter_mut().zip(Direction::ALL.into_iter().rev()) {
            let (after, positions) = board.swipe_with_positions(direction);
            if after == board {
                continue;
            }
            // Take an immediate win before scheduling any subtrees.
            if after.is_won() {
                return Some((direction, Value::WON));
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
            let value = value?;
            if best.is_none_or(|(_, previous)| value > previous) {
                best = Some((direction, value));
            }
        }
        Some(best.expect("an in-progress board has at least one legal swipe"))
    }

    /// Chance node. Each eligible edge and each displayed card are independent.
    fn expected_spawn(
        &self,
        after: Board,
        positions: SpawnPositions,
        hint: Hint,
        remaining: usize,
    ) -> Option<Value> {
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
                    if let Some(evaluator) = self.evaluator {
                        // A learned risk estimate may prefer a small immediate
                        // risk over certain defeat just beyond the horizon.
                        return Some(Value {
                            survival: 1.0,
                            win: 0.0,
                            heuristic: evaluator.evaluate(next, self.counter, lost),
                        });
                    }
                    return Some(Value {
                        survival: if lost { 0.0 } else { 1.0 },
                        win: 0.0,
                        heuristic: self.config.heuristic.evaluate(&next) as f64,
                    });
                }

                self.expected_hint(next, remaining)
            },
        ))
    }

    // The player can choose a different response to each revealed hint.
    fn expected_hint(&self, board: Board, remaining: usize) -> Option<Value> {
        let Some(table) = self.table else {
            return self.evaluate_hints(board, remaining);
        };
        table.get_or_compute(board, self.counter, remaining, || {
            self.evaluate_hints(board, remaining)
        })
    }

    fn evaluate_hints(&self, board: Board, remaining: usize) -> Option<Value> {
        let parallel = self.split_swipe(remaining);
        let Some(counter) = self.counter else {
            let blocks = [Block::B1, Block::B2, Block::B3].into_iter();
            return Value::mean(map_branches(parallel, blocks, |block| {
                Some(self.best_move(board, Hint::new(block), remaining)?.1)
            }));
        };

        // Common denominator, so the integer numerators are exact weights.
        Value::weighted_mean(map_branches(
            parallel,
            counter.next_hints(board),
            |outcome| {
                let branch = Self {
                    counter: Some(counter.after_move(board, outcome.hint)),
                    ..*self
                };
                let (_, value) = branch.best_move(board, outcome.hint, remaining)?;
                Some((outcome.numerator, value))
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board;

    #[test]
    fn attaching_midgame_uses_the_visible_hint_without_guessing_the_deck() {
        let board = board![
            768, 24,  6, 6;
              _,  3, 96, 6;
              3,  2,  3, 3;
              _,  _,  _, 3;
        ];
        let config = ExpectimaxConfig {
            count_cards: true,
            cache: true,
            parallel_depth: 2,
            ..Default::default()
        };
        for hint in [Hint::new(Block::B1), Hint::new(Block::B24)] {
            let mut live = ExpectimaxAgent::new(0, &config);
            let mut baseline = ExpectimaxAgent::new(0, &ExpectimaxConfig::default());
            assert_eq!(live.act(board, hint), baseline.act(board, hint));
            assert!(live.counter.is_none());
        }
    }

    #[test]
    fn an_impossible_observed_hint_drops_the_counter_for_the_rest_of_the_game() {
        let board = board![
            1, 1, 1, 1;
            2, 2, 2, 3;
            3, _, _, _;
            _, _, _, _;
        ];
        let mut agent = ExpectimaxAgent::new(
            0,
            &ExpectimaxConfig {
                count_cards: true,
                ..Default::default()
            },
        );
        agent.act(board, Hint::new(Block::B2));
        assert!(agent.counter.is_some());
        // All four 1s are already on the board. A missed turn or misread
        // could expose a 1 before the expected reshuffle.
        agent.act(board, Hint::new(Block::B1));
        assert!(agent.counter.is_none());
        agent.act(board, Hint::new(Block::B2));
        assert!(agent.counter.is_none());
    }

    #[test]
    fn an_expired_budget_returns_the_completed_first_swipe() {
        let board = board![
            1, _, 2, _;
            _, _, _, _;
            _, _, _, _;
            _, _, _, _;
        ];
        let hint = Hint::new(Block::B3);
        let agent = ExpectimaxAgent::new(
            0,
            &ExpectimaxConfig {
                heuristic: Heuristic::Score,
                parallel_depth: 2,
                cache: true,
                ..Default::default()
            },
        );
        // At depth two Left wins the tie that goes to Right at depth one.
        let expired = Instant::now();
        assert_eq!(
            agent.search().choose(board, hint, Some(expired)),
            (Direction::Right, 1)
        );

        // Interrupt a chance node after a cache miss. A later search must
        // still evaluate it, including all the hints that were skipped.
        let mut search = agent.search();
        search.deadline = Some(expired);
        assert_eq!(search.expected_hint(board, 1), None);
        let table = agent.table.as_ref().unwrap();
        assert!(table.by_sum.is_empty());
        assert_eq!(
            agent.search().choose(board, hint, None),
            (Direction::Left, 2)
        );
    }

    #[test]
    fn next_turn_reuses_the_previous_deeper_iteration() {
        use crate::game::{Game, Start};

        let mut game = Game::new(42, Start::Normal);
        let mut agent = ExpectimaxAgent::new(
            0,
            &ExpectimaxConfig {
                depth: NonZeroUsize::new(3).unwrap(),
                iterative_deepening: true,
                cache: true,
                count_cards: true,
                parallel_depth: 2,
                ..Default::default()
            },
        );
        let direction = agent.act(game.board(), game.hint());
        assert_eq!(agent.last_completed_depth(), 3);
        assert_eq!(
            agent.counter,
            CardCounter::from_opening(game.board(), game.hint())
        );
        game.step(direction);
        let expected_counter = agent.counter.unwrap().after_move(game.board(), game.hint());

        // Isolate the second iteration of the next turn. Depth one has no
        // cacheable nodes, and the previous depth three covered every spawn.
        agent.config.depth = NonZeroUsize::new(2).unwrap();
        agent
            .table
            .as_ref()
            .unwrap()
            .hits
            .store(0, Ordering::Relaxed);
        let board = game.board();
        let expected_hits = Direction::ALL
            .into_iter()
            .map(|direction| {
                board
                    .swipe_with_positions(direction)
                    .1
                    .into_iter()
                    .flatten()
                    .count()
            })
            .sum::<usize>();
        agent.act(board, game.hint());
        assert_eq!(agent.counter, Some(expected_counter));
        assert!(expected_hits > 0);
        assert_eq!(
            agent.table.as_ref().unwrap().hits.load(Ordering::Relaxed),
            expected_hits
        );
    }

    #[test]
    fn position_keeps_every_cell_and_block_rank() {
        let board = board![
               _,    1,     2,    3;
               6,   12,    24,   48;
              96,  192,   384,  768;
            1536, 3072,  6144, 12288;
        ];
        assert_eq!(Position::new(board, None, 1).board, 0x0123_4567_89ab_cdef);
    }

    #[test]
    fn cache_reuses_results_only_for_the_same_depth_and_counter() {
        let opening = board![
            1, 1, 1, 1;
            2, 2, 2, 3;
            _, _, _, _;
           48, _, _, _;
        ];
        let mut agent = ExpectimaxAgent::new(
            0,
            &ExpectimaxConfig {
                cache: true,
                count_cards: true,
                heuristic: Heuristic::Score,
                ..Default::default()
            },
        );
        let board = Board::default().spawn((0, 0), Block::B48);
        agent.counter = CardCounter::from_opening(opening, Hint::new(Block::B3));
        assert!(agent.counter.is_some());
        let first = agent.search().expected_hint(board, 1);
        assert!(first.is_some());
        let table = agent.table.as_ref().unwrap();
        assert_eq!(
            table.get_or_compute(board, agent.counter, 1, || panic!(
                "recomputed a cached position"
            )),
            first
        );
        assert_ne!(agent.search().expected_hint(board, 2), first);

        // A different opening hint leaves only 3s in the deck.
        agent.counter = CardCounter::from_opening(opening, Hint::new(Block::B2));
        assert!(agent.counter.is_some());
        assert_ne!(agent.search().expected_hint(board, 1), first);
    }

    fn cached_positions(table: &TranspositionTable) -> usize {
        table
            .by_sum
            .iter(&Guard::new())
            .map(|(_, bucket)| bucket.len())
            .sum()
    }

    #[test]
    fn overlapping_cache_misses_share_one_slot() {
        let table = TranspositionTable::default();
        let board = Board::default().spawn((0, 0), Block::B48);
        // Simulate another worker finishing the same node during our search.
        let result = table.get_or_compute(board, None, 1, || {
            table.get_or_compute(board, None, 1, || Some(Value::WON))
        });
        assert_eq!(result, Some(Value::WON));
        assert_eq!(cached_positions(&table), 1);
    }

    #[test]
    fn parallel_misses_cache_every_depth_until_eviction() {
        let mut table = TranspositionTable::default();
        let board = Board::default().spawn((0, 0), Block::B48);
        (1..=32).into_par_iter().for_each(|depth| {
            let result = table.get_or_compute(board, None, depth, || Some(Value::WON));
            assert_eq!(result, Some(Value::WON));
        });
        assert_eq!(cached_positions(&table), 32);
        table.evict_through(board.block_sum());
        assert!(table.by_sum.is_empty());
        table
            .get_or_compute(board, None, 1, || Some(Value::WON))
            .unwrap();
        assert_eq!(cached_positions(&table), 1);
    }

    #[test]
    fn concurrent_inserts_survive_tree_splits_and_range_eviction() {
        let mut table = TranspositionTable::default();
        // Two groups of sixteen distinct sums force multiple tree leaves.
        let mut boards = Vec::new();
        for block in [Block::B48, Block::B96] {
            let mut board = Board::default().spawn((3, 3), block);
            boards.push(board);
            for i in 0..15 {
                board = board.spawn((i / 4, i % 4), Block::B1);
                boards.push(board);
            }
        }

        (1..=8).into_par_iter().for_each(|depth| {
            for &board in &boards {
                table
                    .get_or_compute(board, None, depth, || Some(Value::WON))
                    .unwrap();
            }
        });
        assert_eq!(cached_positions(&table), 32 * 8);
        table.evict_through(63);
        assert_eq!(cached_positions(&table), 16 * 8);
        for &board in &boards[16..] {
            for depth in 1..=8 {
                table
                    .get_or_compute(board, None, depth, || panic!("lost cached value"))
                    .unwrap();
            }
        }
    }

    #[test]
    fn next_turn_discards_only_sums_reached_by_the_live_board() {
        let mut agent = ExpectimaxAgent::new(
            0,
            &ExpectimaxConfig {
                cache: true,
                parallel_depth: 2,
                ..Default::default()
            },
        );
        // At depth two, the bonus hint caches one layer with sums 198, 204, 216.
        let board = Board::default().spawn((0, 0), Block::B192);
        let direction = agent.act(board, Hint::new(Block::B24));
        let (after, positions) = board.swipe_with_positions(direction);
        let edge = positions.into_iter().flatten().next().unwrap();
        let future = after.spawn(edge, Block::B24);
        let sums = |agent: &ExpectimaxAgent| {
            let table = agent.table.as_ref().unwrap();
            table
                .by_sum
                .iter(&Guard::new())
                .map(|(&sum, _)| sum)
                .collect::<Vec<_>>()
        };
        assert_eq!(sums(&agent), [198, 204, 216]);

        // Drawing 12 retires the smaller and equal sums. The next 1 adds 205.
        let live = after.spawn(edge, Block::B12);
        agent.act(live, Hint::new(Block::B1));
        assert_eq!(sums(&agent), [205, 216]);
        agent
            .table
            .as_ref()
            .unwrap()
            .get_or_compute(future, None, 1, || {
                panic!("the higher-sum entry should have survived")
            })
            .unwrap();
    }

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
                [3, 2, 1, 0].map(|remaining| agent.search().split_swipe(remaining)),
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
        let agent = ExpectimaxAgent::new(0, &ExpectimaxConfig::default());
        let serial = agent.search().best_move(board, hint, 2);
        assert!(serial.is_some());
        for cache in [false, true] {
            for parallel_depth in [0, 1, 2, 3] {
                let config = ExpectimaxConfig {
                    cache,
                    parallel_depth,
                    ..Default::default()
                };
                let candidate = ExpectimaxAgent::new(0, &config);
                assert_eq!(candidate.search().best_move(board, hint, 2), serial);
            }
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
            assert_eq!(
                agent
                    .search()
                    .best_move(next, Hint::new(block), 1)
                    .unwrap()
                    .0,
                direction
            );
        }
        let value = agent
            .search()
            .expected_spawn(after, positions, Hint::new(Block::B2), 1);
        assert_eq!(value.unwrap().survival, 1.0);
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
        let value = agent
            .search()
            .expected_spawn(after, positions, Hint::new(Block::B24), 0);
        // Two positions with weights 12 and 11. Cards 6, 12 and 24 average 14.
        assert_eq!(
            value.unwrap().heuristic,
            96.0 * 15.0 + 6.0 * 8.0 + 11.5 * 14.0
        );
    }

    #[test]
    fn counted_search_draws_without_replacement_in_each_branch() {
        let opening = board![
            1, 1, 1, 1;
            2, 2, 2, 3;
            _, _, _, _;
           48, _, _, _;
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
        assert_eq!(
            agent.search().expected_hint(board, 1).unwrap().heuristic,
            base + 2.0
        );
        // Two more swipes after the first draw. The third can merge two
        // adjacent 3s if and only if the first two draws are both 3s (1/3).
        // Total contribution is 6 from the deck and 3/3 from that merge.
        assert_eq!(
            agent.search().expected_hint(board, 3).unwrap().heuristic,
            base + 7.0
        );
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
        let value = agent.search().expected_spawn(
            after,
            [Some((0, 0)), None, None, None],
            Hint::new(Block::B2),
            2,
        );
        assert_eq!(value.unwrap().survival, 0.0);
    }
}

#[cfg(test)]
mod evaluator_tests {
    use super::*;
    use crate::board;

    struct ReadCounter;
    impl LeafEvaluator for ReadCounter {
        fn evaluate(&self, board: Board, counter: Option<CardCounter>, lost: bool) -> f64 {
            if lost {
                return -8.0;
            }
            let counter = counter.expect("counted from the opening");
            counter.next_hints(board).map(|p| p.numerator as f64).sum()
        }
    }

    #[test]
    fn custom_evaluation_sees_draw_history_and_prices_losses() {
        let mut agent = ExpectimaxAgent::with_evaluator(
            &ExpectimaxConfig {
                count_cards: true,
                cache: true,
                ..Default::default()
            },
            Arc::new(ReadCounter),
        );
        let game = crate::Game::new(10, crate::Start::Normal);
        agent.act(game.board(), game.hint());
        assert_eq!(
            agent.counter(),
            CardCounter::from_opening(game.board(), game.hint())
        );
        let after = board![
            _,  2,  6, 12;
           12, 24, 48,  3;
            6, 96, 24, 12;
            1, 12, 48, 24;
        ];
        let value = agent
            .search()
            .expected_spawn(
                after,
                [Some((0, 0)), None, None, None],
                Hint::new(Block::B2),
                1,
            )
            .unwrap();
        assert_eq!(value.heuristic, -8.0);
        assert_eq!(value.survival, 1.0);
    }
}
