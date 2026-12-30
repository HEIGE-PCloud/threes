//! Re-evaluate time-ordered public observations without seeing later spawns.
//! Each frame has one 17-byte (board ranks, hint rank) record per game.
//! A zero hint means that game has finished.
use rayon::prelude::*;
use std::io::{self, Read, Write};
use threes::{
    Block::*,
    Board, BoardStatus, Direction, Hint,
    agents::{Agent, CardCounter, FastExpectimaxAgent, FastExpectimaxConfig},
};

// Minimum probability of dying by the horizon after committing to direction d.
// Future decisions can depend on the observed board and next public hint.
fn risk(board: Board, hint: Hint, deck: CardCounter, d: Direction, horizon: usize) -> Option<f64> {
    let (shifted, lanes) = board.swipe_with_positions(d);
    let n = lanes.iter().flatten().count();
    if n == 0 {
        return None;
    }
    // Each remaining turn can fill at most one empty cell.
    if shifted.is_won() || shifted.empty_positions().count() > horizon {
        return Some(0.);
    }
    let mut loss = 0.;
    for pos in lanes.into_iter().flatten() {
        for tile in hint.candidates() {
            let b = shifted.spawn(pos, tile);
            if b.board_status() == BoardStatus::Lost {
                loss += 1.;
            } else if horizon > 1 {
                for next in deck.next_hints(b) {
                    let after = deck.after_move(b, next.hint);
                    let mut best = 1.0_f64;
                    for action in Direction::ALL {
                        if let Some(v) = risk(b, next.hint, after, action, horizon - 1) {
                            best = best.min(v);
                            if best == 0. {
                                break;
                            }
                        }
                    }
                    loss += best * next.numerator as f64 / next.denominator as f64;
                }
            }
        }
    }
    Some(loss / (n * hint.candidates().count()) as f64)
}

fn main() -> io::Result<()> {
    let n = std::env::args().nth(1).unwrap().parse::<usize>().unwrap();
    assert!(n > 0);
    let cfg = FastExpectimaxConfig {
        depth_cap: 8.try_into().unwrap(),
        cutoff: 0.003,
        ..Default::default()
    };
    let tiles = [
        B1, B2, B3, B6, B12, B24, B48, B96, B192, B384, B768, B1536, B3072, B6144, B12288,
    ];
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    assert_eq!(input.len() % (17 * n), 0);
    let games: Vec<_> = (0..n)
        .into_par_iter()
        .map(|lane| {
            let mut agent = FastExpectimaxAgent::new(0, &cfg);
            let mut counter: Option<CardCounter> = None;
            let mut rows = Vec::new();
            for frame in input.chunks_exact(17 * n) {
                let obs = &frame[17 * lane..17 * (lane + 1)];
                if obs[16] == 0 {
                    break;
                }
                let mut b = Board::default();
                for (i, &r) in obs[..16].iter().enumerate() {
                    if r > 0 {
                        b = b.spawn((i / 4, i % 4), tiles[r as usize - 1]);
                    }
                }
                let hint = Hint::new(tiles[obs[16] as usize - 1]);
                let deck = match counter {
                    None => CardCounter::from_opening(b, hint).unwrap(),
                    Some(c) => {
                        assert!(c.next_hints(b).any(|x| x.hint == hint));
                        c.after_move(b, hint)
                    }
                };
                counter = Some(deck);
                let action = agent.act(b, hint);
                let mut row = vec![action as usize as f64];
                for h in [1, 4] {
                    for d in Direction::ALL {
                        row.push(risk(b, hint, deck, d, h).unwrap_or(-1.));
                    }
                }
                rows.push(row);
            }
            rows
        })
        .collect();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for (i, game) in games.iter().enumerate() {
        for (j, row) in game.iter().enumerate() {
            write!(output, "{i},{j}")?;
            for x in row {
                write!(output, ",{x}")?;
            }
            writeln!(output)?;
        }
    }
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use threes::board;

    #[test]
    fn forced_loss_and_bonus_spawns() {
        let opening = board![
            1,2,3,1;
            2,3,1,2;
            3,_,_,_;
            _,_,_,_;
        ];
        let one = Hint::new(B1);
        let deck = CardCounter::from_opening(opening, one).unwrap();
        let b = board![
            3,6,12,24;
            6,12,96,48;
            12,24,6,96;
            24,48,192,_;
        ];
        assert_eq!(risk(b, one, deck, Direction::Up, 1), None);
        assert_eq!(risk(b, one, deck, Direction::Down, 4), Some(1.));
        // The only entry is the top right. 12 merges left, 24 down, 6 loses.
        assert_eq!(
            risk(b, Hint::new(B24), deck, Direction::Down, 1),
            Some(1. / 3.)
        );
        assert_eq!(risk(opening, one, deck, Direction::Right, 4), Some(0.));
    }
}
