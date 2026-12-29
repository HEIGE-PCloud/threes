use clap::Parser;

/// Play with WASD or arrow keys. R restarts, N deals a new game, Q quits.
#[derive(Parser)]
struct Play {
    /// Initial game seed. Omit for a random seed.
    seed: Option<u64>,
}

fn main() -> std::io::Result<()> {
    let args = Play::parse();
    threes::terminal::play(args.seed.unwrap_or_else(rand::random))
}
