//! A shared network scores individual possible spawns. Average its logits
//! over the legal spawns of each swipe before applying the policy softmax.
//! The second head predicts discounted risk of losing from the spawned board.
mod train;
use super::{Agent, CardCounter, ExpectimaxAgent, ExpectimaxConfig, LeafEvaluator, greedy::layout};
use crate::{Board, Direction, Hint};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::{io, path::Path, sync::Arc};
pub use train::{Fit, improve};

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
        Self { weights }
    }

    fn predict(&self, x: &Input) -> Prediction {
        let mut hidden = [0f32; WIDTH];
        for (&xi, row) in x.iter().zip(&self.weights) {
            for (h, w) in hidden.iter_mut().zip(row) {
                *h += xi * w;
            }
        }
        for h in &mut hidden {
            *h = h.max(0.);
        }
        Prediction {
            hidden,
            logit: 10. * x[0] + dot(&hidden, &self.weights[POLICY]),
            risk: 1. / (1. + (2. - dot(&hidden, &self.weights[RISK])).exp()),
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut bytes = b"THREES02".to_vec();
        for &w in self.weights.iter().flatten() {
            if !w.is_finite() {
                return Err(io::Error::other("nonfinite network weight"));
            }
            bytes.extend(w.to_le_bytes());
        }
        std::fs::write(path, bytes)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        if !bytes.starts_with(b"THREES02") || bytes.len() != 8 + ROWS * WIDTH * 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "wrong network version or size",
            ));
        }
        let mut weights = [[0.; WIDTH]; ROWS];
        for (w, chunk) in weights
            .iter_mut()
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
        Ok(Self { weights })
    }
}

#[derive(Clone)]
/// At depth one and risk_weight zero, argmax is exactly the distilled policy.
pub struct PolicyValue {
    pub network: Network,
    pub risk_weight: f32,
}

impl LeafEvaluator for PolicyValue {
    fn evaluate(&self, board: Board, counter: Option<CardCounter>, lost: bool) -> f64 {
        if lost {
            return LOSS as f64;
        }
        let p = self.network.predict(&encode(board, counter));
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
