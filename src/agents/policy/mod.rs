//! A shared network scores individual possible spawns. Average its logits
//! over the legal spawns of each swipe before applying the policy softmax.
//! The second head predicts discounted risk of losing from the spawned board.
mod train;
use super::{CardCounter, LeafEvaluator, greedy::layout};
use crate::Board;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::{io, path::Path};
pub use train::{Fit, improve};

const INPUTS: usize = 40;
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
    /// Zero output weights give the existing Balanced policy before training.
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
        let mut bytes = b"THREES01".to_vec();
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
        if !bytes.starts_with(b"THREES01") || bytes.len() != 8 + ROWS * WIDTH * 4 {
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
