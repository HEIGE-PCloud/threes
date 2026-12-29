//! Paired benchmark. Alternate order within each seed and keep parallelism
//! between games so both searches have one worker per move.
use clap::Parser;
use rayon::prelude::*;
use std::{
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};
use threes::{
    BoardStatus, Game, Start,
    agents::{
        Agent, ExpectimaxAgent, ExpectimaxConfig,
        policy::{Network, PolicyValue},
    },
};

#[derive(Parser)]
struct Args {
    model: PathBuf,
    #[arg(long, default_value = "256")]
    games: NonZeroUsize,
    #[arg(long, default_value_t = 1_000_000)]
    seed: u64,
    #[arg(long, default_value = "2")]
    depth: NonZeroUsize,
    /// Equal soft budget per move, up to the requested depth.
    #[arg(long)]
    time_ms: Option<NonZeroU64>,
    #[arg(long, value_parser=threes::agents::policy::parse_risk, default_value_t=8.)]
    risk_weight: f32,
    /// Compare with the untrained network to separate learning from changes to loss scoring.
    #[arg(long)]
    untrained: bool,
}

struct Stats {
    score: f64,
    largest: i32,
    depth: usize,
    moves: usize,
    seconds: f64,
}

fn play(mut agent: ExpectimaxAgent, seed: u64) -> Stats {
    let mut game = Game::new(seed, Start::Normal);
    let mut depth = 0;
    let start = Instant::now();
    loop {
        let d = agent.act(game.board(), game.hint());
        depth += agent.last_completed_depth();
        let (status, moved) = game.step(d);
        assert!(moved);
        if status != BoardStatus::InProgress {
            break;
        }
    }
    Stats {
        score: game.board().score() as f64,
        largest: game.board().largest_block().unwrap().value(),
        depth,
        moves: game.moves(),
        seconds: start.elapsed().as_secs_f64(),
    }
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();
    let model = Arc::new(PolicyValue {
        network: Network::load(&args.model)?,
        risk_weight: args.risk_weight,
    });
    let initial = Arc::new(PolicyValue {
        network: Network::new(0),
        risk_weight: args.risk_weight,
    });
    let config = ExpectimaxConfig {
        depth: args.depth,
        time_ms: args.time_ms,
        count_cards: true,
        cache: args.depth.get() >= 3,
        ..Default::default()
    };
    let results: Vec<_> = (0..args.games.get())
        .into_par_iter()
        .map(|i| {
            let seed = args.seed.wrapping_add(i as u64);
            let base = || {
                play(
                    if args.untrained {
                        ExpectimaxAgent::with_evaluator(&config, initial.clone())
                    } else {
                        ExpectimaxAgent::new(0, &config)
                    },
                    seed,
                )
            };
            let learned = || {
                play(
                    ExpectimaxAgent::with_evaluator(&config, model.clone()),
                    seed,
                )
            };
            if i % 2 == 0 {
                [base(), learned()]
            } else {
                let b = learned();
                [base(), b]
            }
        })
        .collect();
    let n = results.len() as f64;
    for (i, name) in [
        if args.untrained {
            "untrained"
        } else {
            "Balanced"
        },
        "learned",
    ]
    .iter()
    .enumerate()
    {
        let stats = results.iter().map(|r| &r[i]);
        let moves = stats.clone().map(|r| r.moves).sum::<usize>() as f64;
        let depth = stats.clone().map(|r| r.depth).sum::<usize>() as f64 / moves;
        let ms = stats.clone().map(|r| r.seconds).sum::<f64>() * 1000. / moves;
        let score = stats.clone().map(|r| r.score).sum::<f64>() / n;
        let hits = [1536, 3072, 6144, 12288]
            .map(|tile| stats.clone().filter(|r| r.largest >= tile).count());
        println!(
            "{name} games={n} mean={score:.2} depth={depth:.3} ms/move={ms:.4} reached [1536,3072,6144,12288]={hits:?}"
        );
    }
    if n > 1. {
        let delta = results.iter().map(|r| r[1].score - r[0].score);
        let mean = delta.clone().sum::<f64>() / n;
        let se = (delta.map(|d| (d - mean).powi(2)).sum::<f64>() / ((n - 1.) * n)).sqrt();
        println!(
            "Paired mean score change {mean:+.2}, approximate 95% CI [{:.2}, {:.2}]",
            mean - 1.96 * se,
            mean + 1.96 * se
        );
    }
    Ok(())
}
