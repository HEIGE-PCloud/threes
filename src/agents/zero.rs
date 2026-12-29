//! Public information at a decision node. Search samples the counter's
//! posterior, never the real game's shuffle or random stream.
use super::{Agent, CardCounter, ExpectimaxAgent, ExpectimaxConfig, Heuristic};
use crate::{Block, Board, BoardStatus, Direction, Game, Hint, Start};
use rand::{
    Rng, RngExt, SeedableRng,
    rngs::StdRng,
    seq::{IteratorRandom, SliceRandom},
};
use std::io::{self, Write};

pub const INPUT: usize = 26;
pub const RECORD: usize = 32;
pub const BLOCKED: f32 = -1000.;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub board: Board,
    pub hint: Hint,
    pub counter: CardCounter,
}

impl State {
    pub fn opening(game: &Game) -> Self {
        let board = game.board();
        let hint = game.hint();
        Self {
            board,
            hint,
            counter: CardCounter::from_opening(board, hint).unwrap(),
        }
    }

    /// Sample all three sources of chance in order. Terminal outcomes have
    /// no next draw, so their hint and counter are never read.
    pub fn sample(self, action: Direction, rng: &mut impl Rng) -> (Self, BoardStatus) {
        let (after, positions) = self.board.swipe_with_positions(action);
        let pos = positions
            .into_iter()
            .flatten()
            .choose(rng)
            .expect("legal action");
        let board = after.spawn(pos, self.hint.resolve(rng));
        let status = board.board_status();
        if status.is_terminal() {
            return (Self { board, ..self }, status);
        }
        let mut draws = self.counter.next_hints(board).peekable();
        let mut ticket = rng.random_range(0..draws.peek().unwrap().denominator);
        for draw in draws {
            if ticket < draw.numerator {
                let hint = draw.hint;
                return (
                    Self {
                        board,
                        hint,
                        counter: self.counter.after_move(board, hint),
                    },
                    status,
                );
            }
            ticket -= draw.numerator;
        }
        unreachable!("probabilities sum to one")
    }

    /// Additive logit prior, separate from the network input. The policy
    /// learns a correction. Apply the legal mask again after inference.
    pub fn observation(self) -> [f32; INPUT] {
        self.encode(true)
    }

    /// Pure self-play only needs the rules' legal mask. No heuristic evaluation.
    pub fn masked_observation(self) -> [f32; INPUT] {
        self.encode(false)
    }

    fn encode(self, heuristic: bool) -> [f32; INPUT] {
        let mut x = [0.; INPUT];
        for (v, c) in x.iter_mut().zip(self.board.iter()) {
            *v = c.map_or(0., |b| (1 + b as u8) as f32);
        }
        x[16] = self.hint.candidates().next().unwrap() as u8 as f32;
        x[17..22].copy_from_slice(&self.counter.features());
        let mut top = f32::NEG_INFINITY;
        for (i, d) in Direction::ALL.into_iter().enumerate() {
            let (after, positions) = self.board.swipe_with_positions(d);
            if after == self.board {
                x[22 + i] = BLOCKED;
                continue;
            }
            if !heuristic {
                top = 0.;
                continue;
            }
            let mut count = 0;
            let mut sum = 0.;
            let fills = after.empty_positions().count() == 1;
            for pos in positions.into_iter().flatten() {
                for b in self.hint.candidates() {
                    let next = after.spawn(pos, b);
                    count += 1;
                    sum += if fills && next.board_status() == BoardStatus::Lost {
                        -100.
                    } else {
                        Heuristic::Balanced.evaluate(&next) as f32 / 100.
                    };
                }
            }
            let logit = if after.is_won() {
                100.
            } else {
                sum / count as f32
            };
            top = top.max(logit);
            x[22 + i] = logit;
        }
        for v in &mut x[22..] {
            if *v != BLOCKED {
                *v = (*v - top).max(-12.);
            }
        }
        x
    }
}

/// One training example per decision. Last two columns are populated
/// only after the complete episode, never sent to the neural evaluator.
pub fn record(x: [f32; INPUT], policy: [f32; 4]) -> [f32; RECORD] {
    let mut r = [0.; RECORD];
    r[..INPUT].copy_from_slice(&x);
    r[INPUT..30].copy_from_slice(&policy);
    r
}

pub fn finish(records: &mut [[f32; RECORD]], board: Board) {
    let rank = board.largest_block().unwrap() as u8 + 1;
    for (i, r) in records.iter_mut().rev().enumerate() {
        r[30] = rank as f32;
        r[31] = (i + 1) as f32;
    }
}

pub fn write_rows<const N: usize>(out: &mut impl Write, rows: &[[f32; N]]) -> io::Result<()> {
    for v in rows.iter().flatten() {
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

pub fn expert(seed: u64, config: &ExpectimaxConfig) -> Vec<[f32; RECORD]> {
    let mut game = Game::new(seed, Start::Normal);
    let mut agent = ExpectimaxAgent::new(seed, config);
    let mut rows = Vec::new();
    loop {
        let d = agent.act(game.board(), game.hint());
        let s = State {
            board: game.board(),
            hint: game.hint(),
            counter: agent.counter().expect("expert counts from deal"),
        };
        let mut policy = [0.; 4];
        policy[d as usize] = 1.;
        rows.push(record(s.observation(), policy));
        if game.step(d).0.is_terminal() {
            break;
        }
    }
    finish(&mut rows, game.board());
    rows
}

/// Synthetic practice positions only. Split the missing second 6144 into
/// progressively smaller pieces. Start from a real public counter in a
/// mature bonus cycle, then sample future outcomes from that counter.
pub fn practice(seed: u64, level: usize) -> State {
    use Block::*;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut state = State::opening(&Game::new(seed, Start::Normal));
    // Use valid draws below the bonus threshold to advance the public count.
    for _ in 0..rng.random_range(30..90) {
        let hint = state
            .counter
            .next_hints(state.board)
            .choose(&mut rng)
            .unwrap()
            .hint;
        state.counter = state.counter.after_move(state.board, hint);
        state.hint = hint;
    }
    assert!(level <= 5);
    let mut tiles = vec![B6144, B6144];
    for _ in 0..level {
        let b = tiles.pop().unwrap().previous().unwrap();
        tiles.extend([b, b]);
    }
    let mut cells: Vec<_> = (0..16).map(|i| (i / 4, i % 4)).collect();
    cells.shuffle(&mut rng);
    let mut board = Board::default();
    for tile in tiles {
        board = board.spawn(cells.pop().unwrap(), tile);
    }
    let low = [B1, B2, B3, B6, B12, B24, B48];
    for _ in 0..rng.random_range(3..=7) {
        board = board.spawn(cells.pop().unwrap(), low[rng.random_range(0..low.len())]);
    }
    State { board, ..state }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn observations_do_not_reveal_the_future() {
        let mut rng = StdRng::seed_from_u64(98);
        for seed in 0..32 {
            let game = Game::new(seed, Start::Normal);
            let mut s = State::opening(&game);
            for _ in 0..100 {
                let x = s.observation();
                let d = Direction::ALL
                    .into_iter()
                    .filter(|&d| {
                        let legal = s.board.swipe(d) != s.board;
                        assert_eq!(x[22 + d as usize] != BLOCKED, legal);
                        legal
                    })
                    .choose(&mut rng)
                    .unwrap();
                let (next, status) = s.sample(d, &mut rng);
                assert_eq!(status, next.board.board_status());
                assert!(
                    s.hint
                        .candidates()
                        .any(|b| b.value() == next.board.block_sum() - s.board.block_sum())
                );
                if status.is_terminal() {
                    break;
                }
                assert!(
                    s.counter
                        .next_hints(next.board)
                        .any(|draw| draw.hint == next.hint)
                );
                assert_eq!(next.counter, s.counter.after_move(next.board, next.hint));
                s = next;
            }
        }
    }
    #[test]
    fn practice_is_playable_and_expert_labels_are_legal() {
        for level in 0..=5 {
            for seed in 0..50 {
                let s = practice(seed, level);
                assert_eq!(s.board.board_status(), BoardStatus::InProgress);
                assert_eq!(s.board.largest_block(), Some(Block::B6144));
                assert!(s.board.block_sum() >= 12288);
            }
        }
        let rows = expert(
            42,
            &ExpectimaxConfig {
                count_cards: true,
                ..Default::default()
            },
        );
        for (i, x) in rows.iter().enumerate() {
            assert_eq!(x[31], (rows.len() - i) as f32);
            assert_eq!(x[30], rows[0][30]);
            assert_eq!(x[26..30].iter().sum::<f32>(), 1.);
            for a in 0..4 {
                if x[26 + a] > 0. {
                    assert_ne!(x[22 + a], BLOCKED);
                }
            }
        }
    }
}
