//! Run with `cargo run --release --bin evaluate -- --agent random --games 10000 --seed 0`.
use std::num::NonZeroUsize;

use clap::{Command, arg, value_parser};
use rayon::prelude::*;
use threes::{
    Start,
    agents::RandomAgent,
    evaluation::{EvaluationSummary, evaluate_parallel, summarize},
};

fn main() {
    let args = Command::new("evaluate")
        .about("Evaluate an agent over a reproducible batch of normal-start games")
        .arg(
            arg!(--agent <NAME> "Agent to evaluate")
                .value_parser(["random"])
                .default_value("random"),
        )
        .arg(
            arg!(--games <N> "Number of games")
                .value_parser(value_parser!(NonZeroUsize))
                .default_value("10000"),
        )
        .arg(
            arg!(--seed <SEED> "First game seed. Agent seeds start at SEED + N")
                .value_parser(value_parser!(u64))
                .default_value("0"),
        )
        .get_matches();

    let agent = args.get_one::<String>("agent").unwrap();
    let games = args.get_one::<NonZeroUsize>("games").unwrap().get();
    let seed = *args.get_one::<u64>("seed").unwrap();

    // Wrapping keeps even a batch starting at u64::MAX reproducible.
    let seeds = (0..games).into_par_iter().map(|i| {
        let game_seed = seed.wrapping_add(i as u64);
        (game_seed, game_seed.wrapping_add(games as u64))
    });
    let results: Vec<_> = evaluate_parallel::<RandomAgent>(seeds, Start::Normal).collect();
    let summary = summarize(&results).expect("the game count is positive");

    println!("Agent     {agent}");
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
    let percent = |count: usize| 100.0 * count as f64 / summary.episodes as f64;
    let mut reached = summary.episodes;
    for (block, &count) in &summary.largest_blocks {
        println!(
            "{:6} {count:10} {:9.2}% {:9.2}%",
            block.value(),
            percent(count),
            percent(reached)
        );
        reached -= count;
    }
}
