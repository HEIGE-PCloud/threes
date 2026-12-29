use clap::Parser;
use std::sync::Arc;
use std::{io, num::NonZeroUsize, path::PathBuf, time::Instant};
use threes::{
    Block, Start,
    agents::{
        ExpectimaxConfig,
        policy::{Learned, Network, PolicyValue, improve},
    },
    evaluation::evaluate_batch,
};

/// Distill counted Expectimax into a policy, then search with the new network.
#[derive(Parser)]
struct Train {
    /// Fresh directory for generation checkpoints.
    output: PathBuf,
    /// Start from existing weights. Set --seed to the next unused game seed.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Generate one replay for scripts/train_mlx.py instead of CPU training.
    #[arg(long, conflicts_with_all=["validation_games","rounds","epochs"])]
    export: bool,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value = "4")]
    rounds: NonZeroUsize,
    /// Normal starts per round.
    #[arg(long, default_value = "128")]
    games: NonZeroUsize,
    /// Teacher search depth in swipes.
    #[arg(long, default_value = "2")]
    depth: NonZeroUsize,
    /// Passes over each new generation.
    #[arg(long, default_value = "2")]
    epochs: NonZeroUsize,
    #[arg(long, value_parser = threes::agents::policy::parse_risk, default_value_t = 8.0)]
    risk_weight: f32,
    /// Compare checkpoints on fixed, disjoint seeds and save best.bin by wins, then mean score.
    #[arg(long)]
    validation_games: Option<NonZeroUsize>,
    #[arg(long, default_value_t = 500000)]
    validation_seed: u64,
    /// Validation swipes. Defaults to the teacher depth.
    #[arg(long)]
    validation_depth: Option<NonZeroUsize>,
}

fn main() -> io::Result<()> {
    let args = Train::parse();
    if let Some(n) = args.validation_games {
        let train_len = args.games.get() as u128 * args.rounds.get() as u128;
        if (args.validation_seed.wrapping_sub(args.seed) as u128) < train_len
            || args.seed.wrapping_sub(args.validation_seed) < n.get() as u64
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "training and validation seeds overlap",
            ));
        }
    }
    let network = match args.resume {
        Some(path) => Network::load(&path)?,
        None => Network::new(args.seed),
    };
    let mut model = PolicyValue {
        network,
        risk_weight: args.risk_weight,
    };
    if !args.export && !model.network.cpu_trainable() {
        return Err(io::Error::other(
            "use scripts/train_mlx.py to train wide or raw models",
        ));
    }
    std::fs::create_dir(&args.output)?;
    if args.export {
        return threes::agents::policy::export(
            &model,
            args.seed,
            args.games,
            args.depth,
            &args.output,
        );
    }
    let mut seed = args.seed;
    let mut best = (0, f64::NEG_INFINITY);
    for round in 1..=args.rounds.get() {
        let start = Instant::now();
        let fit = improve(&mut model, seed, args.games, args.depth, args.epochs);
        seed = seed.wrapping_add(args.games.get() as u64);
        let checkpoint = args.output.join(format!("round-{round:03}.bin"));
        let temp = checkpoint.with_extension("tmp");
        model.network.save(&temp)?;
        std::fs::rename(temp, &checkpoint)?;
        println!(
            "{} positions={} policy_ce={:.5} risk_mse={:.5} seconds={:.2} next_seed={seed}",
            checkpoint.display(),
            fit.positions,
            fit.cross_entropy,
            fit.risk_mse,
            start.elapsed().as_secs_f32()
        );
        if let Some(games) = args.validation_games {
            let depth = args.validation_depth.unwrap_or(args.depth);
            let config = ExpectimaxConfig {
                depth,
                count_cards: true,
                cache: depth.get() >= 3,
                ..Default::default()
            };
            let summary = evaluate_batch::<Learned>(
                games,
                args.validation_seed,
                Start::Normal,
                &(config, Arc::new(model.clone())),
            );
            let reached = |tile| {
                summary
                    .largest_blocks
                    .range(tile..)
                    .map(|(_, count)| count)
                    .sum::<usize>()
            };
            let score = summary.scores.mean;
            let rank = (summary.wins(), score);
            let improved = rank > best;
            if improved {
                best = rank;
                let temp = args.output.join("best.tmp");
                std::fs::copy(&checkpoint, &temp)?;
                std::fs::rename(temp, args.output.join("best.bin"))?;
            }
            println!(
                "validation round={round} mean={score:.2} games={games} wins={} win_rate={:.6} reached_1536={} reached_3072={} reached_6144={} best={improved}",
                summary.wins(),
                summary.win_rate(),
                reached(Block::B1536),
                reached(Block::B3072),
                reached(Block::B6144)
            );
        }
    }
    Ok(())
}
