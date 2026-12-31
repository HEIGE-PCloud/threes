//! Read a frozen JAX evaluation trace on stdin, validate it with Rust and
//! independently reconstruct the one-row-per-game results CSV.
use std::collections::BTreeMap;
use std::io::{self, Read};
use threes::{
    Block, Board, Direction, Hint,
    agents::{CardCounter, zero::State},
};

#[derive(Clone, Copy)]
struct Move {
    state: State,
    top: [bool; 4],
    points: u32,
    rank: u32,
    done: bool,
}

impl Move {
    // Ties can depend on logits not present in the stored visit distribution.
    // Require at least one top move and legal spawn explaining the observation.
    fn matches(self, next: Option<Board>) -> bool {
        Direction::ALL.into_iter().zip(self.top).any(|(d, top)| {
            if !top {
                return false;
            }
            let (after, spawns) = self.state.board.swipe_with_positions(d);
            spawns.into_iter().flatten().any(|pos| {
                self.state.hint.candidates().any(|card| {
                    let b = after.spawn(pos, card);
                    next.is_none_or(|target| target == b)
                        && b.score() == self.points
                        && b.largest_block().map(|x| x as u32 + 1) == Some(self.rank)
                        && b.board_status().is_terminal() == self.done
                })
            })
        })
    }
}

#[derive(Default)]
struct Deal {
    last: Option<Move>,
    count: u32,
    first: [u32; 4],
}

fn main() -> io::Result<()> {
    let mut cells = [None; 16];
    cells[15] = Some(Block::B12288);
    for i in (1..15).rev() {
        cells[i] = cells[i + 1].unwrap().previous();
    }
    let mut input = io::BufReader::new(io::stdin().lock());
    let mut deals = BTreeMap::<u32, Deal>::new();
    let mut buf = [0u8; 140];
    while input.read(&mut buf[..1])? != 0 {
        input.read_exact(&mut buf[1..])?;
        let word = |j: usize| u32::from_le_bytes(buf[4 * j..4 * j + 4].try_into().unwrap());
        let (id, turn) = (word(0), word(1));
        let deal = deals.entry(id).or_default();
        assert_eq!(turn, deal.count + 1, "misordered deal {id}");
        let row: [f32; 30] = std::array::from_fn(|i| f32::from_bits(word(5 + i)));
        let board = Board::from(std::array::from_fn(|r| {
            std::array::from_fn(|c| cells[row[4 * r + c] as usize])
        }));
        let hint = Hint::new(cells[1 + row[16] as usize].unwrap());
        let counter = if let Some(last) = deal.last {
            assert!(
                !last.done && last.matches(Some(board)),
                "illegal move before {id}/{turn}"
            );
            let counter = last.state.counter;
            assert!(
                counter.next_hints(board).any(|h| h.hint == hint),
                "illegal hint at {id}/{turn}"
            );
            counter.after_move(board, hint)
        } else {
            assert!(board.iter().flatten().all(|b| *b <= Block::B3));
            CardCounter::from_opening(board, hint).expect("invalid opening")
        };
        let state = State {
            board,
            hint,
            counter,
        };
        let features = state.masked_observation();
        assert!(
            features.iter().zip(row).all(|(a, b)| (a - b).abs() < 1e-6),
            "observation mismatch at {id}/{turn}"
        );
        let policy = &row[26..];
        assert!(
            policy
                .iter()
                .enumerate()
                .all(|(i, p)| *p >= 0. && (*p == 0. || features[22 + i] == 0.))
        );
        assert!((policy.iter().sum::<f32>() - 1.).abs() < 1e-5);
        let best = policy.iter().copied().fold(0., f32::max);
        let step = Move {
            state,
            top: std::array::from_fn(|j| policy[j] == best),
            points: word(2),
            rank: word(3),
            done: word(4) == 1,
        };
        if step.done {
            assert!(
                step.matches(None),
                "impossible terminal result for {id}/{turn}"
            );
        }
        deal.last = Some(step);
        deal.count = turn;
        for (i, hit) in deal.first.iter_mut().enumerate() {
            if *hit == 0 && step.rank >= 12 + i as u32 {
                *hit = turn;
            }
        }
    }
    assert!(!deals.is_empty());
    println!("id,moves,score,rank,first_1536,first_3072,first_6144,first_12288");
    for (id, deal) in deals {
        let last = deal.last.unwrap();
        assert!(
            last.done,
            "incomplete game {id}, through move {}",
            deal.count
        );
        let [a, b, c, d] = deal.first;
        println!(
            "{id},{},{},{},{a},{b},{c},{d}",
            deal.count, last.points, last.rank
        );
    }
    Ok(())
}
