//! A shared network scores individual possible spawns. Average its logits
//! over the legal spawns of each swipe before applying the policy softmax.
//! The second head predicts discounted risk of losing from the spawned board.
mod train;
use super::{Agent, CardCounter, ExpectimaxAgent, ExpectimaxConfig, LeafEvaluator, greedy::layout};
use crate::{Board, Direction, Hint};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::{io, path::Path, sync::Arc};
pub use train::{Fit, export, improve};

const INPUTS: usize = 72;
const WIDTH: usize = 32;
const POLICY: usize = INPUTS;
const RISK: usize = INPUTS + 1;
const ROWS: usize = INPUTS + 2;
const LOSS: f32 = -100.0;
type Input = [f32; INPUTS];
type Row = [f32; WIDTH];

fn encode(board: Board, counter: Option<CardCounter>) -> Input {
    let mut x = [0.; INPUTS];
    x[..13].copy_from_slice(&layout(&board));
    if let Some(counter) = counter {
        x[13..18].copy_from_slice(&counter.features());
    }
    let mut largest = 0;
    for (i, cell) in board.iter().enumerate() {
        if let Some(b) = cell {
            let rank = *b as usize + 1;
            largest = largest.max(rank);
            x[18 + i] = rank as f32 / 10.;
            if rank <= 3 {
                x[33 + rank] += 0.25;
            }
        }
    }
    x[37] = largest as f32 / 10.;
    x[38] = (x[34] - x[35]).abs();
    x[39] = 1.; // hidden bias
    // Keep large tiles connected and model which parts of the board are
    // still mobile. Distinguish edge lanes from interior lanes.
    let ranks: [u8; 16] =
        std::array::from_fn(|i| board.cell((i / 4, i % 4)).map_or(0, |b| b as u8 + 1));
    let mut top = [0u8; 3];
    for &rank in &ranks {
        let mut carry = rank;
        for slot in &mut top {
            if carry > *slot {
                std::mem::swap(slot, &mut carry);
            }
        }
    }
    for (i, &a) in ranks.iter().enumerate() {
        for (axis, step) in [1, 4].into_iter().enumerate() {
            let pos = if axis == 0 { i % 4 } else { i / 4 };
            let lane = if axis == 0 { i / 4 } else { i % 4 };
            if a == 0 {
                x[40 + lane] += 0.25;
            }
            if pos == 3 {
                continue;
            }
            let b = ranks[i + step];
            let compatible = |a: u8, b: u8| (a + b == 3 && a > 0 && b > 0) || (a >= 3 && a == b);
            if compatible(a, b) {
                x[44 + lane] += 0.5;
                x[48 + pos] += 0.5;
                if a >= 6 {
                    x[51] += 0.5;
                }
            }
            if a != 0 && b != 0 {
                if a.abs_diff(b) == 1 && a.min(b) >= 3 {
                    x[52 + lane] += 0.5;
                }
                if a.max(b) == top[0] && a.min(b) == top[1] {
                    x[56] += 1.;
                }
                if a.max(b) == top[1] && a.min(b) == top[2] {
                    x[57] += 1.;
                }
                if b > a && b >= 5 {
                    x[58 + lane] += 0.5;
                }
            }
            if pos < 2 && compatible(a, ranks[i + 2 * step]) {
                if b == 0 {
                    x[62 + lane] += 0.5;
                } else if b > a.max(2) {
                    x[66] += 0.5;
                } else {
                    x[67] += 0.5;
                }
            }
        }
    }
    x[68] = f32::from(ranks[0] == top[0]);
    x[69] = f32::from(ranks[1] == top[1] || ranks[4] == top[1]);
    x[70] = f32::from(top[0] - top[1]) / 4.;
    x[71] = f32::from(top[1] - top[2]) / 4.;
    x
}

#[derive(Clone)]
pub struct Network {
    weights: [Row; ROWS],
    // Additional groups of 32 hidden units for wide MLX checkpoints.
    extra: Vec<[Row; ROWS]>,
    raw: bool,
}

struct Prediction {
    hidden: Row,
    logit: f32,
    risk: f32,
}

fn dot(a: &Row, b: &Row) -> f32 {
    let mut sums = [0.; 4];
    for i in 0..WIDTH {
        sums[i % 4] += a[i] * b[i];
    }
    sums.into_iter().sum()
}

impl Network {
    /// Start with Balanced logits and a constant loss estimate.
    pub fn new(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut weights = [[0.; WIDTH]; ROWS];
        for row in &mut weights[..INPUTS] {
            for w in row {
                *w = rng.random_range(-0.35..0.35);
            }
        }
        Self {
            weights,
            extra: Vec::new(),
            raw: false,
        }
    }

    fn hidden(weights: &[Row; ROWS], x: &Input) -> Row {
        let mut hidden = [0f32; WIDTH];
        for (&xi, row) in x.iter().zip(weights) {
            for (h, w) in hidden.iter_mut().zip(row) {
                *h += xi * w;
            }
        }
        for h in &mut hidden {
            *h = h.max(0.);
        }
        hidden
    }

    pub fn cpu_trainable(&self) -> bool {
        self.extra.is_empty() && !self.raw
    }

    fn predict(&self, x: &Input) -> Prediction {
        let hidden = Self::hidden(&self.weights, x);
        let mut logit =
            (if self.raw { 0. } else { 10. * x[0] }) + dot(&hidden, &self.weights[POLICY]);
        let mut risk = dot(&hidden, &self.weights[RISK]) - 2.;
        for group in &self.extra {
            let h = Self::hidden(group, x);
            logit += dot(&h, &group[POLICY]);
            risk += dot(&h, &group[RISK]);
        }
        Prediction {
            hidden,
            logit,
            risk: 1. / (1. + (-risk).exp()),
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut bytes = if self.raw { b"THREES03" } else { b"THREES02" }.to_vec();
        for &w in std::iter::once(&self.weights)
            .chain(&self.extra)
            .flatten()
            .flatten()
        {
            if !w.is_finite() {
                return Err(io::Error::other("nonfinite network weight"));
            }
            bytes.extend(w.to_le_bytes());
        }
        std::fs::write(path, bytes)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let len = ROWS * WIDTH * 4;
        let raw = bytes.starts_with(b"THREES03");
        if (!raw && !bytes.starts_with(b"THREES02"))
            || ![8 + len, 8 + 4 * len].contains(&bytes.len())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "wrong network version or size",
            ));
        }
        let mut weights = [[0.; WIDTH]; ROWS];
        let mut extra = vec![[[0.; WIDTH]; ROWS]; (bytes.len() - 8) / len - 1];
        for (w, chunk) in std::iter::once(&mut weights)
            .chain(&mut extra)
            .flatten()
            .flatten()
            .zip(bytes[8..].as_chunks::<4>().0)
        {
            *w = f32::from_le_bytes(*chunk);
            if !w.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "nonfinite network weight",
                ));
            }
        }
        Ok(Self {
            weights,
            extra,
            raw,
        })
    }
}

/// At depth one and risk_weight zero, argmax is exactly the distilled policy.
#[derive(Clone)]
pub struct PolicyValue {
    pub network: Network,
    pub risk_weight: f32,
}

// Bit planes within each cell distinguish empty and all fifteen ranks.
// The last two slots pad to the same matrix size used by the layout model.
fn raw_input(board: Board, counter: Option<CardCounter>) -> Input {
    let mut x = [0.; INPUTS];
    for (i, cell) in board.iter().enumerate() {
        let code = cell.map_or(0, |b| b as u8 + 1);
        for bit in 0..4 {
            x[i * 4 + bit] = ((code >> bit) & 1) as f32;
        }
    }
    if let Some(c) = counter {
        x[64..69].copy_from_slice(&c.features());
    }
    x[69] = 1.;
    x
}

impl LeafEvaluator for PolicyValue {
    fn evaluate(&self, board: Board, counter: Option<CardCounter>, lost: bool) -> f64 {
        if lost {
            return LOSS as f64;
        }
        let x = if self.network.raw {
            raw_input(board, counter)
        } else {
            encode(board, counter)
        };
        let p = self.network.predict(&x);
        (p.logit - self.risk_weight * p.risk).max(LOSS + 1.) as f64
    }
}

/// CLI validation shared by training, evaluation and live play.
pub fn parse_risk(s: &str) -> Result<f32, String> {
    s.parse::<f32>()
        .ok()
        .filter(|x| x.is_finite() && *x >= 0.)
        .ok_or_else(|| "expected a finite non-negative risk weight".into())
}

/// Agent adapter for reproducible evaluation with shared weights.
pub struct Learned(ExpectimaxAgent);

impl Agent for Learned {
    type Config = (ExpectimaxConfig, Arc<PolicyValue>);
    fn new(_: u64, (search, evaluator): &Self::Config) -> Self {
        Self(ExpectimaxAgent::with_evaluator(search, evaluator.clone()))
    }
    fn act(&mut self, board: Board, hint: Hint) -> Direction {
        self.0.act(board, hint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Block, Game, Start};

    #[test]
    fn raw_features_preserve_each_tile_and_visible_counts() {
        let game = Game::new(42, Start::Normal);
        let counter = CardCounter::from_opening(game.board(), game.hint());
        let x = raw_input(game.board(), counter);
        assert_eq!(&x[64..69], &counter.unwrap().features());
        assert_eq!(&x[69..], &[1., 0., 0.]);
        let mut cell = Some(Block::B12288);
        for rank in (0..=15).rev() {
            let board = Board::from([[cell; 4]; 4]);
            let raw = raw_input(board, None);
            let encoded = encode(board, None);
            for i in 0..16 {
                let bits = &raw[4 * i..4 * i + 4];
                let code = bits.iter().rev().fold(0, |n, &bit| 2 * n + bit as i32);
                assert_eq!(code, rank);
                assert_eq!((encoded[18 + i] * 10.).round() as i32, code);
            }
            cell = cell.and_then(Block::previous);
        }
    }

    #[test]
    fn wide_heads_reduce_before_sigmoid() {
        let mut network = Network::new(0);
        network.extra = vec![[[0.; WIDTH]; ROWS]; 3];
        let mut x = [0.; INPUTS];
        x[39] = 1.;
        for row in &mut network.extra {
            row[39][0] = 1.;
            row[POLICY][0] = 2.;
            row[RISK][0] = 1.;
        }
        let p = network.predict(&x);
        assert_eq!(p.logit, 6.);
        assert!((p.risk - 0.7310586).abs() < 1e-6);
    }
}
