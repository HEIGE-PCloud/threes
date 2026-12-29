use std::num::{NonZeroU64, NonZeroUsize};

use clap::Parser;
use threes::agents::{ExpectimaxConfig, Heuristic};

/// Play through iPhone Mirroring with Expectimax. Space switches to manual
/// control and back. Q or Esc quits.
///
/// Start at the opening deal to count cards. Mid-game starts use the visible
/// hint and assume equal chances of 1, 2 and 3 for future hints.
///
/// Redirect output to read a single board and hint without sending moves.
#[derive(Parser)]
struct Iphone {
    /// Start with manual arrow-key control.
    #[arg(long)]
    manual: bool,

    /// Number of swipes to search, including the current move.
    #[arg(long, default_value_t = ExpectimaxConfig::default().depth)]
    depth: NonZeroUsize,

    /// Search depths 1 through --depth, keeping the last completed move.
    #[arg(long)]
    iterative_deepening: bool,

    /// Soft budget per move in milliseconds. Enables iterative deepening up to --depth.
    #[arg(long)]
    time_ms: Option<NonZeroU64>,

    /// Split the first K swipes across Rayon workers. Zero disables splitting.
    #[arg(long, default_value_t = 2)]
    parallel_depth: usize,

    /// Cache positions across turns and discard sums the live board has reached.
    #[arg(long)]
    cache: bool,

    /// Evaluate the board after the last spawn.
    #[arg(long, value_enum, default_value_t = ExpectimaxConfig::default().heuristic)]
    heuristic: Heuristic,

    /// Search with a network produced by train.
    #[arg(long, conflicts_with = "heuristic")]
    model: Option<std::path::PathBuf>,

    /// Penalty for predicted discounted losses.
    #[arg(long, requires="model", value_parser=threes::agents::policy::parse_risk, default_value_t=8.0)]
    risk_weight: f32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Iphone::parse();

    #[cfg(target_os = "macos")]
    {
        use threes::agents::{Agent, ExpectimaxAgent};
        let config = ExpectimaxConfig {
            depth: args.depth,
            iterative_deepening: args.iterative_deepening,
            time_ms: args.time_ms,
            parallel_depth: args.parallel_depth,
            cache: args.cache,
            heuristic: args.heuristic,
            count_cards: true,
        };
        let agent = if let Some(path) = args.model {
            use threes::agents::policy::{Network, PolicyValue};
            let evaluator = PolicyValue {
                network: Network::load(&path)?,
                risk_weight: args.risk_weight,
            };
            ExpectimaxAgent::with_evaluator(&config, std::sync::Arc::new(evaluator))
        } else {
            ExpectimaxAgent::new(0, &config)
        };
        threes::terminal::watch(
            || {
                let frame = threes::capture::iphone_window()?;
                Ok(threes::vision::recognize(&frame)?)
            },
            threes::input::send_arrow,
            agent,
            !args.manual,
        )
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = args;
        Err("iPhone Mirroring requires macOS".into())
    }
}
