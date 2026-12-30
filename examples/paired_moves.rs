//! Batched move oracle for experiments/paired.py. One persistent agent per
//! lane. Input is 16 row-major ranks and one public hint rank per lane.
//! A zero hint marks padding. Output is one direction byte per lane.
use clap::{Parser, Subcommand};
use rayon::prelude::*;
use std::{
    io::{self, Read, Write},
    num::NonZeroUsize,
};
use threes::{
    Block::*,
    Board, Direction, Hint,
    agents::{Agent, ExpectimaxAgent, ExpectimaxConfig, FastExpectimaxAgent, FastExpectimaxConfig},
};

#[derive(Parser)]
struct Args {
    games: NonZeroUsize,
    #[command(subcommand)]
    agent: Choice,
}

#[derive(Subcommand)]
enum Choice {
    Expectimax(ExpectimaxConfig),
    FastExpectimax(FastExpectimaxConfig),
}

fn serve<A: Agent + Send>(games: usize, config: &A::Config) -> io::Result<()> {
    let mut agents: Vec<_> = (0..games).map(|i| A::new(i as u64, config)).collect();
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut frame = vec![0; 17 * games];
    let mut moves = Vec::with_capacity(games);
    while input.read(&mut frame[..1])? != 0 {
        input.read_exact(&mut frame[1..])?;
        agents
            .par_iter_mut()
            .zip(frame.par_chunks_exact(17))
            .map(|(agent, row)| {
                let blocks = [
                    B1, B2, B3, B6, B12, B24, B48, B96, B192, B384, B768, B1536, B3072, B6144,
                    B12288,
                ];
                if row[16] == 0 {
                    return 0;
                }
                let mut board = Board::default();
                for (i, &rank) in row[..16].iter().enumerate() {
                    if rank > 0 {
                        board = board.spawn((i / 4, i % 4), blocks[rank as usize - 1]);
                    }
                }
                let hint = Hint::new(blocks[row[16] as usize - 1]);
                match agent.act(board, hint) {
                    Direction::Up => 0,
                    Direction::Down => 1,
                    Direction::Left => 2,
                    Direction::Right => 3,
                }
            })
            .collect_into_vec(&mut moves);
        output.write_all(&moves)?;
        output.flush()?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args = Args::parse();
    match args.agent {
        Choice::Expectimax(config) => serve::<ExpectimaxAgent>(args.games.get(), &config),
        Choice::FastExpectimax(config) => serve::<FastExpectimaxAgent>(args.games.get(), &config),
    }
}
