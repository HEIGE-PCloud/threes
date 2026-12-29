use clap::Parser;
use rayon::prelude::*;
use std::{
    io::{self, BufWriter, Write},
    num::NonZeroUsize,
    path::PathBuf,
};
use threes::agents::{
    ExpectimaxConfig,
    zero::{expert, write_rows},
};

/// Export normal games from a counted Expectimax teacher in seed order.
#[derive(Parser)]
struct Args {
    output: PathBuf,
    #[arg(long, default_value_t = 100000)]
    seed: u64,
    #[arg(long, default_value = "4096")]
    games: NonZeroUsize,
    #[arg(long, default_value = "2")]
    depth: NonZeroUsize,
}

fn main() -> io::Result<()> {
    let args = Args::parse();
    let config = ExpectimaxConfig {
        depth: args.depth,
        count_cards: true,
        cache: args.depth.get() >= 3,
        ..Default::default()
    };
    let mut out = BufWriter::new(std::fs::File::create_new(args.output)?);
    let mut moves = 0;
    let mut hits = [0; 4];
    for start in (0..args.games.get()).step_by(128) {
        let end = args.games.get().min(start + 128);
        let games: Vec<_> = (start..end)
            .into_par_iter()
            .map(|i| expert(args.seed.wrapping_add(i as u64), &config))
            .collect();
        for rows in games {
            moves += rows.len();
            for (i, n) in hits.iter_mut().enumerate() {
                *n += usize::from(rows[0][30] >= 12. + i as f32);
            }
            write_rows(&mut out, &rows)?;
        }
        out.flush()?;
        println!("games={end} positions={moves} reached={hits:?}");
    }
    Ok(())
}
