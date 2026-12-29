use clap::Parser;
use std::{io, num::NonZeroUsize, path::PathBuf, time::Instant};
use threes::agents::policy::{Network, PolicyValue, improve};

/// Distill counted Expectimax into a policy, then search with the new network.
#[derive(Parser)]
struct Train {
    /// Fresh directory for generation checkpoints.
    output: PathBuf,
    /// Start from existing weights. Set --seed to the next unused game seed.
    #[arg(long)]
    resume: Option<PathBuf>,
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
    #[arg(long, value_parser = threes::agents::policy::parse_risk, default_value_t = 16.0)]
    risk_weight: f32,
}

fn main() -> io::Result<()> {
    let args = Train::parse();
    let network = match args.resume {
        Some(path) => Network::load(&path)?,
        None => Network::new(args.seed),
    };
    let mut model = PolicyValue {
        network,
        risk_weight: args.risk_weight,
    };
    std::fs::create_dir(&args.output)?;
    let mut seed = args.seed;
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
    }
    Ok(())
}
