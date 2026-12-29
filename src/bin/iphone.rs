use std::num::NonZeroUsize;

use clap::Parser;
use threes::agents::{ExpectimaxConfig, Heuristic};

/// Play through iPhone Mirroring with Expectimax. Space switches to manual
/// control and back. Q or Esc quits.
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

    /// Evaluate the board after the last spawn.
    #[arg(long, value_enum, default_value_t = ExpectimaxConfig::default().heuristic)]
    heuristic: Heuristic,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Iphone::parse();

    #[cfg(target_os = "macos")]
    {
        use threes::agents::{Agent, ExpectimaxAgent};
        let config = ExpectimaxConfig {
            depth: args.depth,
            heuristic: args.heuristic,
            // A live session can start mid-game, without the initial deck history.
            count_cards: true,
        };
        let agent = ExpectimaxAgent::new(0, &config);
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
