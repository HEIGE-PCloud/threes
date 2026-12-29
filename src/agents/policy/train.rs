use super::*;
use crate::{BoardStatus, Game, Start};
use rand::seq::SliceRandom;
use rayon::prelude::*;
use std::num::NonZeroUsize;

/// A snapshot from the teacher's trajectory. The policy sees the pending
/// hint. Risk is learned on the actual spawned board, before the next hint.
#[derive(Clone, Copy)]
struct Example {
    board: Board,
    hint: Hint,
    counter: Option<CardCounter>,
    action: Direction,
    next: Board,
    risk: f32,
}

impl Example {
    // Shared by CPU backpropagation and GPU replay export.
    fn outcomes(&self, mut visit: impl FnMut(usize, Option<Input>)) {
        for (i, dir) in Direction::ALL.into_iter().enumerate() {
            let (after, positions) = self.board.swipe_with_positions(dir);
            if after == self.board {
                continue;
            }
            let fills = after.empty_positions().count() == 1;
            for pos in positions.into_iter().flatten() {
                for block in self.hint.candidates() {
                    let next = after.spawn(pos, block);
                    let lost = fills && next.board_status() == BoardStatus::Lost;
                    visit(i, (!lost).then(|| encode(next, self.counter)));
                }
            }
        }
    }
}

fn play(seed: u64, config: &ExpectimaxConfig, teacher: Arc<PolicyValue>) -> Vec<Example> {
    let mut game = Game::new(seed, Start::Normal);
    let mut agent = ExpectimaxAgent::with_evaluator(config, teacher);
    let mut examples: Vec<Example> = Vec::new();
    loop {
        let board = game.board();
        let hint = game.hint();
        let action = agent.act(board, hint);
        let (status, moved) = game.step(action);
        assert!(moved);
        if status.is_terminal() {
            // Terminal values are known. One move before a loss, the
            // discounted loss target is 1. Wins incur no loss.
            let mut risk = if status == BoardStatus::Lost {
                1.0
            } else {
                0.0
            };
            for e in examples.iter_mut().rev() {
                e.risk = risk;
                risk *= 0.98;
            }
            return examples;
        }
        examples.push(Example {
            board,
            hint,
            counter: agent.counter(),
            action,
            next: game.board(),
            risk: 0.,
        });
    }
}

type Weights = [Row; ROWS];

impl Network {
    fn backward(&self, x: &Input, p: &Prediction, d_policy: f32, d_risk: f32, grad: &mut Weights) {
        let mut delta = [0.; WIDTH];
        for (i, d) in delta.iter_mut().enumerate() {
            let h = p.hidden[i];
            if h > 0. {
                grad[POLICY][i] += h * d_policy;
                grad[RISK][i] += h * d_risk;
                *d = self.weights[POLICY][i] * d_policy + self.weights[RISK][i] * d_risk;
            }
        }
        for (&xi, row) in x.iter().zip(grad) {
            for (g, d) in row.iter_mut().zip(delta) {
                *g += xi * d;
            }
        }
    }

    /// Differentiate cross-entropy through the uniform average over spawns.
    /// Illegal swipes are masked and terminal losses have constant logits.
    fn accumulate(&self, e: &Example, grad: &mut Weights) -> (f32, f32) {
        let x = encode(e.next, e.counter);
        let p = self.predict(&x);
        self.backward(&x, &p, 0., p.risk - e.risk, grad);
        let risk_error = (p.risk - e.risk).powi(2);

        let mut branches = Vec::with_capacity(12);
        let mut logits = [f32::NEG_INFINITY; 4];
        let mut counts = [0f32; 4];
        let mut sums = [0.; 4];
        e.outcomes(|i, outcome| {
            counts[i] += 1.;
            if let Some(x) = outcome {
                let p = self.predict(&x);
                sums[i] += p.logit.max(LOSS + 1.);
                if p.logit > LOSS + 1. {
                    branches.push((i, x, p));
                }
            } else {
                sums[i] += LOSS;
            }
        });
        for i in 0..4 {
            if counts[i] > 0. {
                logits[i] = sums[i] / counts[i];
            }
        }
        let max = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let weights = logits.map(|v| (v - max).exp());
        let total = weights.iter().sum::<f32>();
        for (i, x, p) in branches {
            let target = f32::from(Direction::ALL[i] == e.action);
            let derivative = (weights[i] / total - target) / counts[i];
            self.backward(&x, &p, derivative, 0., grad);
        }
        let chosen = Direction::ALL.iter().position(|&d| d == e.action).unwrap();
        (total.ln() + max - logits[chosen], risk_error)
    }
}

// Reset moments at the start of each generation, so a weights-only
// checkpoint and the next seed suffice to reproduce a continuation.
struct Adam {
    first: Weights,
    second: Weights,
    steps: i32,
}

impl Adam {
    fn step(&mut self, model: &mut Network, grad: &Weights, size: usize) {
        self.steps += 1;
        let scale =
            0.003 * (1. - 0.999f32.powi(self.steps)).sqrt() / (1. - 0.9f32.powi(self.steps));
        for (r, row) in grad.iter().enumerate() {
            for (i, &g) in row.iter().enumerate() {
                let g = g / size as f32;
                let m = &mut self.first[r][i];
                let v = &mut self.second[r][i];
                *m = 0.9 * *m + 0.1 * g;
                *v = 0.999 * *v + 0.001 * g * g;
                model.weights[r][i] -= scale * *m / (v.sqrt() + 1e-8);
            }
        }
    }
}

fn generate(
    model: &PolicyValue,
    seed: u64,
    games: NonZeroUsize,
    depth: NonZeroUsize,
) -> Vec<Example> {
    let config = ExpectimaxConfig {
        depth,
        count_cards: true,
        cache: depth.get() >= 3,
        ..Default::default()
    };
    let teacher = Arc::new(model.clone());
    (0..games.get())
        .into_par_iter()
        .map(|i| play(seed.wrapping_add(i as u64), &config, teacher.clone()))
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

/// Write replay as little-endian float features and fixed-size labels.
/// Indices are one-based, with 0 padding and -1 denoting terminal loss.
pub fn export(
    model: &PolicyValue,
    seed: u64,
    games: NonZeroUsize,
    depth: NonZeroUsize,
    dir: &Path,
) -> io::Result<()> {
    use std::io::{BufWriter, Write};
    let mut features = BufWriter::new(std::fs::File::create_new(dir.join("features.bin"))?);
    let mut labels = BufWriter::new(std::fs::File::create_new(dir.join("labels.bin"))?);
    let mut index = 0i32;
    for e in generate(model, seed, games, depth) {
        let mut slots = [[0i32; 12]; 4];
        let mut counts = [0; 4];
        let mut rows = Vec::with_capacity(12);
        rows.push(encode(e.next, e.counter));
        e.outcomes(|i, x| {
            slots[i][counts[i]] = match x {
                Some(input) => {
                    rows.push(input);
                    index + rows.len() as i32
                }
                None => -1,
            };
            counts[i] += 1;
        });
        labels.write_all(&(index + 1).to_le_bytes())?;
        labels.write_all(&(e.action as i32).to_le_bytes())?;
        labels.write_all(&e.risk.to_le_bytes())?;
        for slot in slots.into_iter().flatten() {
            labels.write_all(&slot.to_le_bytes())?;
        }
        index += rows.len() as i32;
        for value in rows.into_iter().flatten() {
            features.write_all(&value.to_le_bytes())?;
        }
    }
    features.flush()?;
    labels.flush()
}

pub struct Fit {
    pub positions: usize,
    pub cross_entropy: f64,
    pub risk_mse: f64,
}

/// Fixed-depth, deterministic policy improvement. Parallel collection
/// preserves seed order and each game gets its own counter and search cache.
pub fn improve(
    model: &mut PolicyValue,
    seed: u64,
    games: NonZeroUsize,
    depth: NonZeroUsize,
    epochs: NonZeroUsize,
) -> Fit {
    assert!(
        model.network.cpu_trainable(),
        "use the MLX trainer for wide or raw models"
    );
    let mut examples = generate(model, seed, games, depth);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut adam = Adam {
        first: [[0.; WIDTH]; ROWS],
        second: [[0.; WIDTH]; ROWS],
        steps: 0,
    };
    let mut fit = Fit {
        positions: examples.len(),
        cross_entropy: 0.,
        risk_mse: 0.,
    };
    for _ in 0..epochs.get() {
        examples.shuffle(&mut rng);
        for batch in examples.chunks(128) {
            let mut grad = [[0.; WIDTH]; ROWS];
            for example in batch {
                let (ce, mse) = model.network.accumulate(example, &mut grad);
                fit.cross_entropy += ce as f64;
                fit.risk_mse += mse as f64;
            }
            adam.step(&mut model.network, &grad, batch.len());
        }
    }
    let samples = examples.len() as f64 * epochs.get() as f64;
    fit.cross_entropy /= samples;
    fit.risk_mse /= samples;
    fit
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trajectory() -> Vec<Example> {
        play(
            12,
            &ExpectimaxConfig {
                depth: NonZeroUsize::MIN,
                count_cards: true,
                ..Default::default()
            },
            Arc::new(PolicyValue {
                network: Network::new(1),
                risk_weight: 0.,
            }),
        )
    }

    #[test]
    fn targets_follow_the_real_trajectory_backwards() {
        let games = trajectory();
        let mut game = Game::new(12, Start::Normal);
        for (i, e) in games.iter().rev().enumerate() {
            assert!((e.risk - 0.98f32.powi(i as i32)).abs() < 1e-5);
        }
        for e in games {
            assert_eq!(game.board(), e.board);
            assert_eq!(game.hint(), e.hint);
            assert!(e.counter.is_some());
            assert!(game.step(e.action).1);
            assert_eq!(game.board(), e.next);
        }
    }

    #[test]
    fn gradients_match_policy_and_discounted_loss_cross_entropy() {
        let mut model = Network::new(2);
        model.weights[POLICY].fill(0.04);
        model.weights[RISK].fill(-0.03);
        let games = trajectory();
        let e = games.iter().find(|e| e.hint.is_bonus()).unwrap();
        let loss = |net: &Network| {
            let policy = net.accumulate(e, &mut [[0.; WIDTH]; ROWS]).0;
            let risk = net.predict(&encode(e.next, e.counter)).risk;
            policy - e.risk * risk.ln() - (1. - e.risk) * (1. - risk).ln()
        };
        let mut grad = [[0.; WIDTH]; ROWS];
        model.accumulate(e, &mut grad);
        for r in [0, POLICY, RISK] {
            let (i, g) = grad[r]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let mut plus = model.clone();
            let mut minus = model.clone();
            let h = 0.002;
            plus.weights[r][i] += h;
            minus.weights[r][i] -= h;
            let estimate = (loss(&plus) - loss(&minus)) / (2. * h);
            assert!((estimate - g).abs() < 0.002, "{r}: {estimate} vs {g}");
        }
    }
}
