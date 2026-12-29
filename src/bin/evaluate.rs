use std::{num::NonZeroUsize, path::PathBuf, sync::Arc};
use threes::{
    Board, Direction, Hint,
    agents::{
        Agent,
        policy::{Network, PolicyValue},
    },
};

use clap::{CommandFactory, Parser, Subcommand, error::ErrorKind};
use threes::{
    Start,
    agents::{ExpectimaxAgent, ExpectimaxConfig, GreedyAgent, GreedyConfig, RandomAgent},
    evaluation::evaluate_batch,
};

/// Evaluate an agent over a reproducible batch of normal-start games.
#[derive(Parser)]
struct Evaluate {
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
    /// Search with a learned policy and discounted loss predictor.
    Learned {
        #[arg(conflicts_with = "heuristic")]
        model: PathBuf,
        #[arg(long, value_parser = threes::agents::policy::parse_risk, default_value_t = 16.0)]
        risk_weight: f32,
        #[command(flatten)]
        search: ExpectimaxConfig,
    },
}

struct Learned(ExpectimaxAgent);

impl Agent for Learned {
    type Config = (ExpectimaxConfig, Arc<PolicyValue>);
    fn new(_: u64, (search, evaluator): &Self::Config) -> Self {
        Self(ExpectimaxAgent::with_evaluator(search, evaluator.clone()))
    }
    fn act(&mut self, board: Board, hint: Hint) -> Direction {
        self.0.act(board, hint)
    }
}

fn main() -> std::io::Result<()> {
    let Evaluate {
        games,
        seed,
        agent,
        legacy_agent,
    } = Evaluate::parse();
    if legacy_agent.is_some() && agent.is_some() {
        Evaluate::command()
            .error(
                ErrorKind::ArgumentConflict,
                "choose either --agent random or an agent subcommand",
            )
            .exit();
    }

    let summary = match agent.unwrap_or_default() {
        AgentCommand::Learned {
            model,
            risk_weight,
            search,
        } => {
            println!(
                "Agent     learned {} (risk weight {risk_weight})",
                model.display()
            );
            println!("Search    {search:?}");
            let network = Network::load(&model)?;
            let config = (
                search,
                Arc::new(PolicyValue {
                    network,
                    risk_weight,
                }),
            );
            evaluate_batch::<Learned>(games, seed, Start::Normal, &config)
        }
        AgentCommand::Random => {
            println!("Agent     random");
            evaluate_batch::<RandomAgent>(games, seed, Start::Normal, &())
        }
        AgentCommand::Expectimax(config) => {
            println!("Agent     expectimax");
            println!("Depth     {}", config.depth);
            println!(
                "Iterative deepening {}",
                config.iterative_deepening || config.time_ms.is_some()
            );
            if let Some(ms) = config.time_ms {
                println!("Time per move {ms} ms");
            }
            println!("Parallel depth {}", config.parallel_depth);
            println!("Cache     {}", config.cache);
            println!("Count cards {}", config.count_cards);
            println!("Heuristic {:?}", config.heuristic);
            evaluate_batch::<ExpectimaxAgent>(games, seed, Start::Normal, &config)
        }
        AgentCommand::Greedy(config) => {
            println!("Agent     greedy");
            println!("Heuristic {:?}", config.heuristic);
            println!("Tie break {:?}", config.tie_breaking);
            println!("Use hint  {}", config.use_hint);
            evaluate_batch::<GreedyAgent>(games, seed, Start::Normal, &config)
        }
    };
    println!("Episodes  {}", summary.episodes);
    println!("Start     Normal");
    println!("Seed      {seed}\n");
    print!("{summary}");
    Ok(())
}
