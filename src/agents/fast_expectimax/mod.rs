//! Single-threaded bitboard search for the parallel episode runner.
//! Inspired by halfrost/threes-ai (ai/ai.go, utils/utils.go at e049f3f).
//! Keep our visible-hint information, bonus deck, and terminal rules.
mod packed;

use super::{Agent, CardCounter};
use crate::game::{Block, Board, Direction, Hint};
use packed::{Packed, Swipe, TABLES, Tables};
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, clap::Args)]
pub struct FastExpectimaxConfig {
    /// Fixed number of swipes including the root, instead of adaptive depth.
    #[arg(long, conflicts_with = "depth_cap")]
    pub depth: Option<NonZeroUsize>,
    /// Adaptive cap in additional swipes after the root (Halfrost convention).
    #[arg(long, default_value_t = Self::default().depth_cap)]
    pub depth_cap: NonZeroUsize,
    /// Evaluate branches below this cumulative chance probability. Zero disables.
    #[arg(long, default_value_t = Self::default().cutoff, value_parser = parse_cutoff)]
    pub cutoff: f64,
}

fn parse_cutoff(s: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| "cutoff must be in [0, 1]".to_owned())
}

impl Default for FastExpectimaxConfig {
    fn default() -> Self {
        Self {
            depth: None,
            depth_cap: NonZeroUsize::new(4).unwrap(),
            cutoff: 0.0001,
        }
    }
}

// Direct mapped, one per active game. Collisions replace entries, never
// reuse values unless the complete key matches.
const CACHE_BITS: u32 = 15;

pub struct FastExpectimaxAgent {
    config: FastExpectimaxConfig,
    counter: Option<CardCounter>,
    cache: Vec<Option<Entry>>,
}

// Cache at the point after insertion and before drawing the next hint.
// Path probability matters because it determines the effective horizon.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    board: Packed,
    counter: CardCounter,
    remaining: usize,
    probability: f64,
}
#[derive(Clone, Copy)]
struct Entry {
    key: Key,
    value: f64,
}

impl Agent for FastExpectimaxAgent {
    type Config = FastExpectimaxConfig;

    fn new(_: u64, config: &Self::Config) -> Self {
        assert!((0.0..=1.0).contains(&config.cutoff));
        Self {
            config: *config,
            counter: None,
            cache: vec![None; 1 << CACHE_BITS],
        }
    }

    fn act(&mut self, board: Board, hint: Hint) -> Direction {
        // The episode runner always starts from the deal. Without history,
        // evaluate only the current hint instead of inventing a deck.
        let counter = match self.counter {
            None => CardCounter::from_opening(board, hint),
            Some(c) => c
                .next_hints(board)
                .any(|x| x.hint == hint)
                .then(|| c.after_move(board, hint)),
        };
        self.counter = counter;
        let remaining = self.config.depth.map_or_else(
            || adaptive(board).min(self.config.depth_cap.get()),
            |d| d.get() - 1,
        );
        let mut search = Search {
            tables: &TABLES,
            cache: &mut self.cache,
            cutoff: self.config.cutoff,
        };
        let swipes = search.tables.swipes(board.into());
        let (index, _) = search.best(&swipes, hint, counter, remaining, 1.);
        Direction::ALL[index]
    }
}

// Match Halfrost's distinct-rank rule and two-quadrant variance adjustment,
// including the unassigned row/column at index 2 in CalculateVariance.
fn adaptive(board: Board) -> usize {
    let mut bits = 0u16;
    let (mut max, mut pos) = (0, 0);
    let mut ranks = [0; 16];
    for (i, cell) in board.iter().enumerate() {
        let r = cell.map_or(0, |b| b as i32 + 1);
        if r > max {
            max = r;
            pos = i;
        }
        bits |= 1 << r;
        ranks[i] = r;
    }
    let depth = ((bits >> 3).count_ones() as usize).saturating_sub(2).max(3);
    if max < 9 || pos / 4 == 2 || pos % 4 == 2 {
        return depth;
    }
    let diagonal = |i: usize| (i / 4 < 2) == (i % 4 < 2);
    let pair = ranks
        .iter()
        .enumerate()
        .filter(|(i, _)| diagonal(*i) == diagonal(pos))
        .map(|(_, r)| *r);
    let mean = pair.clone().sum::<i32>() / 8;
    let variance = pair.map(|r| (r - mean).pow(2)).sum::<i32>() / 7;
    let spread = (variance as f64).sqrt().sqrt().ceil() as i32;
    depth + if max - spread <= 4 { 2 } else { 0 }
}

struct Search<'a> {
    tables: &'a Tables,
    cache: &'a mut [Option<Entry>],
    cutoff: f64,
}

// Above every possible eight-line heuristic. A winning swipe ends play.
const WIN: f64 = 1_000_000.;

impl Search<'_> {
    fn best(
        &mut self,
        swipes: &[Swipe; 4],
        hint: Hint,
        counter: Option<CardCounter>,
        remaining: usize,
        prob: f64,
    ) -> (usize, f64) {
        if let Some(i) = swipes.iter().position(|m| m.board.won()) {
            return (i, WIN);
        }
        let mut best = (0, f64::NEG_INFINITY);
        let width = hint.candidates().count() as f64;
        for (i, m) in swipes.iter().enumerate() {
            if m.spawns == 0 {
                continue;
            }
            let n = width * m.spawns.count_ones() as f64;
            let p = prob / n;
            let mut sum = 0.;
            let mut lanes = m.spawns;
            while lanes != 0 {
                let shift = lanes.trailing_zeros();
                lanes &= lanes - 1;
                for card in hint.candidates() {
                    let next = Packed(m.board.0 | ((card as u64 + 1) << shift));
                    sum += if let Some(c) = counter
                        && remaining > 0
                        && p >= self.cutoff
                    {
                        self.draw(next, c, remaining, p)
                    } else {
                        self.tables.score(next)
                    };
                }
            }
            let value = sum / n;
            if value > best.1 {
                best = (i, value);
            }
        }
        best
    }

    fn draw(&mut self, board: Packed, counter: CardCounter, remaining: usize, p: f64) -> f64 {
        let key = Key {
            board,
            counter,
            remaining,
            probability: if self.cutoff == 0. { 1. } else { p },
        };
        let index = (board.0.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - CACHE_BITS)) as usize;
        if let Some(e) = self.cache[index]
            && e.key == key
        {
            return e.value;
        }
        let swipes = self.tables.swipes(board);
        if swipes.iter().all(|m| m.spawns == 0) {
            return 0.;
        }
        let max = Some(self.tables.largest(board));
        let mut value = 0.;
        for draw in counter.next_hints_max(max) {
            let q = draw.numerator as f64 / draw.denominator as f64;
            let next = counter.after_move_max(max, draw.hint);
            // Choose a fresh best action for each public hint. Its hidden
            // candidates are averaged inside best, after choosing a swipe.
            value += q * self
                .best(&swipes, draw.hint, Some(next), remaining - 1, p * q)
                .1;
        }
        self.cache[index] = Some(Entry { key, value });
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BoardStatus, Game, Start, board};
    use Block::*;

    // Deliberately use Board and the public counter to check the ordering
    // of max, displayed hint, hidden candidate and edge chance nodes.
    fn reference(board: Board, hint: Hint, c: CardCounter, depth: usize, p: f64, cut: f64) -> f64 {
        let mut best = f64::NEG_INFINITY;
        for d in Direction::ALL {
            let (after, lines) = board.swipe_with_positions(d);
            if after == board {
                continue;
            }
            if after.is_won() {
                return WIN;
            }
            let n = (lines.iter().flatten().count() * hint.candidates().count()) as f64;
            let mut sum = 0.;
            for pos in lines.into_iter().flatten() {
                for card in hint.candidates() {
                    let b = after.spawn(pos, card);
                    if b.board_status() == BoardStatus::Lost {
                        continue;
                    }
                    if depth == 1 || p / n < cut {
                        sum += TABLES.score(b.into());
                        continue;
                    }
                    for x in c.next_hints(b) {
                        let q = x.numerator as f64 / x.denominator as f64;
                        sum += q * reference(
                            b,
                            x.hint,
                            c.after_move(b, x.hint),
                            depth - 1,
                            p / n * q,
                            cut,
                        );
                    }
                }
            }
            best = best.max(sum / n)
        }
        best
    }

    #[test]
    fn packed_search_matches_unpacked_expectation() {
        let game = Game::new(42, Start::Normal);
        let mut c = CardCounter::from_opening(game.board(), game.hint()).unwrap();
        let board = board![768,384,192,96;3,6,12,24;2,3,1,2;1,_,3,3];
        let mut cache = vec![None; 1 << CACHE_BITS];
        for step in 0..45 {
            let draw = c.next_hints(board).next().unwrap();
            if matches!(step, 0 | 20 | 21 | 22 | 40 | 41 | 42 | 44) {
                for (cutoff, p) in [(0., 1.), (0.01, 1.), (0.01, 0.05)] {
                    let mut search = Search {
                        tables: &TABLES,
                        cache: &mut cache,
                        cutoff,
                    };
                    let hint = Hint::new(B96);
                    let value = search
                        .best(&TABLES.swipes(board.into()), hint, Some(c), 2, p)
                        .1;
                    let expected = reference(board, hint, c, 3, p, cutoff);
                    assert!(
                        (value - expected).abs() < 1e-7,
                        "{step}: {value} vs {expected}"
                    );
                }
            }
            c = c.after_move(board, draw.hint);
        }
    }

    #[test]
    fn terminal_states_override_heuristic() {
        let board = board![6144,6144,1,2;_,_,_,_;_,_,_,_;_,_,_,_];
        let mut a = FastExpectimaxAgent::new(0, &Default::default());
        assert!(board.swipe(a.act(board, Hint::new(B1))).is_won());
        let lost = board![3,6,3,6;6,3,6,3;3,6,3,6;6,3,6,3];
        assert_eq!(TABLES.score(lost.into()), 0.);
        let live = board![3,6,3,6;6,3,6,3;3,6,3,6;6,3,6,6];
        assert!(TABLES.score(live.into()) > 0.);
    }

    #[test]
    fn cap_is_additional_to_the_first_swipe() {
        let g = Game::new(960, Start::Normal);
        assert_eq!(adaptive(g.board()), 3);
        assert_eq!(
            adaptive(board![6144,3072,1536,768;48,96,192,384;24,12,6,3;1,2,_,_]),
            10
        );
    }
}
