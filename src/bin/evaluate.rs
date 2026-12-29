//! Run with `cargo run --release --bin evaluate -- greedy --heuristic empty-cells`.
use std::num::NonZeroUsize;

use clap::{CommandFactory, Parser, Subcommand, error::ErrorKind};
use rayon::prelude::*;
use threes::{
    Start,
    agents::{ExpectimaxAgent, ExpectimaxConfig, GreedyAgent, GreedyConfig, RandomAgent},
    evaluation::{EvaluationSummary, evaluate_parallel, summarize},
};

/// Evaluate an agent over a reproducible batch of normal-start games.
#[derive(Parser)]
#[command(name = "evaluate")]
struct Cli {
    /// Number of games.
    #[arg(long, global = true, default_value = "10000")]
    games: NonZeroUsize,

    /// First game seed. Agent seeds start at SEED + GAMES.
    #[arg(long, global = true, default_value_t = 0)]
    seed: u64,

    // Keep accepting the original --agent random invocation.
    #[arg(long = "agent", hide = true, value_parser = ["random"])]
    legacy_agent: Option<String>,

    #[command(subcommand)]
    agent: Option<AgentCommand>,
}

#[derive(Default, Subcommand)]
enum AgentCommand {
    /// Choose uniformly among legal swipes (default).
    #[default]
    Random,
    /// Choose a swipe using a board heuristic.
    Greedy(GreedyConfig),
    /// Search with the visible hint and an optional count of both decks.
    Expectimax(ExpectimaxConfig),
}

fn main() {
    let args = Cli::parse();
    if args.legacy_agent.is_some() && args.agent.is_some() {
        Cli::command()
            .error(
                ErrorKind::ArgumentConflict,
                "choose either --agent random or an agent subcommand",
            )
            .exit();
    }
    let games = args.games.get();
    let seed = args.seed;

    // Wrapping keeps even a batch starting at u64::MAX reproducible.
    let seeds = (0..games).into_par_iter().map(|i| {
        let game_seed = seed.wrapping_add(i as u64);
        (game_seed, game_seed.wrapping_add(games as u64))
    });
    let results: Vec<_> = match args.agent.unwrap_or_default() {
        AgentCommand::Random => {
            println!("Agent     random");
            evaluate_parallel::<RandomAgent>(seeds, Start::Normal, &()).collect()
        }
        AgentCommand::Expectimax(config) => {
            println!("Agent     expectimax");
            println!("Depth     {}", config.depth);
            println!("Count cards {}", config.count_cards);
            println!("Heuristic {:?}", config.heuristic);
            evaluate_parallel::<ExpectimaxAgent>(seeds, Start::Normal, &config).collect()
        }
        AgentCommand::Greedy(config) => {
            println!("Agent     greedy");
            println!("Heuristic {:?}", config.heuristic);
            println!("Tie break {:?}", config.tie_breaking);
            println!("Use hint  {}", config.use_hint);
            evaluate_parallel::<GreedyAgent>(seeds, Start::Normal, &config).collect()
        }
    };
    let summary = summarize(&results).expect("the game count is positive");

    println!("Episodes  {}", summary.episodes);
    println!("Start     Normal");
    println!("Seed      {seed}");
    print_summary(&summary);
}

fn print_summary(summary: &EvaluationSummary) {
    let scores = summary.scores;
    let moves = summary.moves;
    println!("\n{:12} {:>12} {:>12}", "", "Score", "Moves");
    for (label, score, count) in [
        ("Mean", scores.mean, moves.mean),
        ("Std dev", scores.std_dev, moves.std_dev),
        ("Min", scores.min, moves.min),
        ("P10", scores.p10, moves.p10),
        ("Median", scores.median, moves.median),
        ("P90", scores.p90, moves.p90),
        ("Max", scores.max, moves.max),
    ] {
        println!("{label:12} {score:12.2} {count:12.2}");
    }

    println!("\nLargest block distribution");
    println!(
        "{:>6} {:>10} {:>10} {:>10}",
        "Block", "Count", "Exact", "At least"
    );
    // Keep enough digits to show even a single occurrence in a large batch.
    let precision = ((summary.episodes as f64).log10().ceil() as usize)
        .saturating_sub(2)
        .max(2);
    let percent = |count: usize| 100.0 * count as f64 / summary.episodes as f64;
    let mut reached = summary.episodes;
    for (block, &count) in &summary.largest_blocks {
        println!(
            "{:6} {count:10} {:9.precision$}% {:9.precision$}%",
            block.value(),
            percent(count),
            percent(reached)
        );
        reached -= count;
    }
}
