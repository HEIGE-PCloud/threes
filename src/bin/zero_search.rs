//! Batched PUCT with stochastic outcomes. One pending leaf per game.
//! The tree samples from the public counter, never the environment RNG.
use clap::Parser;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use std::{
    io::{self, BufWriter, Read, Write},
    num::NonZeroUsize,
    path::PathBuf,
};
use threes::{
    BoardStatus, Direction, Game, Start,
    agents::zero::{BLOCKED, INPUT, RECORD, State, finish, practice, record, write_rows},
};

#[derive(Parser)]
struct Args {
    output: PathBuf,
    #[arg(long)]
    seed: u64,
    #[arg(long)]
    games: NonZeroUsize,
    #[arg(long, default_value = "1024")]
    batch: NonZeroUsize,
    /// Zero selects the masked policy with no tree search.
    #[arg(long, default_value_t = 8)]
    simulations: u32,
    /// Start synthetic endgames, cycling through levels 0..=N.
    #[arg(long, value_parser=clap::value_parser!(u8).range(0..=5))]
    practice: Option<u8>,
    /// Explore during training only.
    #[arg(long)]
    explore: bool,
}

#[derive(Default)]
struct Edge {
    prior: f32,
    total: f32,
    visits: u32,
    // Distinct decisions reached by sampling this action's chance node.
    children: Vec<usize>,
}

struct Node {
    state: State,
    x: [f32; INPUT],
    edges: [Edge; 4],
    value: Option<f32>,
    win: Option<usize>,
}

impl Node {
    fn new(state: State) -> Self {
        let win = if state.board.contains(threes::Block::B6144) {
            Direction::ALL
                .iter()
                .position(|&d| state.board.swipe(d).is_won())
        } else {
            None
        };
        Self {
            state,
            x: state.observation(),
            edges: Default::default(),
            value: None,
            win,
        }
    }

    fn expand(&mut self, response: [f32; 5]) {
        let mut mass = 0.;
        for (i, e) in self.edges.iter_mut().enumerate() {
            if self.x[22 + i] != BLOCKED {
                e.prior = response[i].max(1e-6);
                mass += e.prior;
            }
        }
        assert!(mass > 0.);
        for e in &mut self.edges {
            e.prior /= mass;
        }
        self.value = Some(if self.win.is_some() { 1. } else { response[4] });
    }

    fn select(&self) -> usize {
        let visits = self.edges.iter().map(|e| e.visits).sum::<u32>();
        let scale = 0.23 * ((visits + 1) as f32).sqrt();
        self.edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.prior > 0.)
            .map(|(i, e)| {
                let q = if e.visits == 0 {
                    self.value.unwrap() - 0.015
                } else {
                    e.total / e.visits as f32
                };
                (i, q + scale * e.prior / (1. + e.visits as f32))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    }
}

struct Tree {
    nodes: Vec<Node>,
    path: Vec<(usize, usize)>,
    pending: Option<usize>,
}

impl Tree {
    fn new(s: State) -> Self {
        Self {
            nodes: vec![Node::new(s)],
            path: Vec::new(),
            pending: None,
        }
    }

    fn backup(&mut self, v: f32) {
        // Single-player game. No sign flip or discount along the path.
        for (node, action) in self.path.drain(..) {
            let e = &mut self.nodes[node].edges[action];
            e.total += v;
            e.visits += 1;
        }
    }

    fn descend(&mut self, rng: &mut StdRng) -> Option<[f32; INPUT]> {
        let mut n = 0;
        loop {
            let node = &self.nodes[n];
            if node.value.is_none() {
                self.pending = Some(n);
                return Some(node.x);
            }
            if let Some(action) = node.win {
                self.path.push((n, action));
                self.backup(1.);
                return None;
            }
            let a = node.select();
            self.path.push((n, a));
            let (state, status) = node.state.sample(Direction::ALL[a], rng);
            if status.is_terminal() {
                self.backup(f32::from(status == BoardStatus::Won));
                return None;
            }
            n = match node.edges[a]
                .children
                .iter()
                .find(|&&id| self.nodes[id].state == state)
            {
                Some(&id) => id,
                None => {
                    let id = self.nodes.len();
                    self.nodes[n].edges[a].children.push(id);
                    self.nodes.push(Node::new(state));
                    id
                }
            };
        }
    }

    fn receive(&mut self, response: [f32; 5], noise: Option<&mut StdRng>) {
        let n = self.pending.take().unwrap();
        let node = &mut self.nodes[n];
        node.expand(response);
        if n == 0
            && let Some(rng) = noise
        {
            // Normalize independent exponential draws (Dirichlet alpha=1).
            let draws: [f32; 4] = std::array::from_fn(|i| {
                if node.edges[i].prior > 0. {
                    -rng.random_range(1e-6f32..1.).ln()
                } else {
                    0.
                }
            });
            let sum = draws.iter().sum::<f32>();
            for (e, x) in node.edges.iter_mut().zip(draws) {
                e.prior = 0.9 * e.prior + 0.1 * x / sum;
            }
        }
        let v = node.value.unwrap();
        self.backup(v);
    }

    fn policy(&self) -> [f32; 4] {
        let root = &self.nodes[0];
        if let Some(a) = root.win {
            return std::array::from_fn(|i| f32::from(i == a));
        }
        let count = root.edges.iter().map(|e| e.visits).sum::<u32>();
        std::array::from_fn(|i| {
            let e = &root.edges[i];
            if count == 0 {
                e.prior
            } else {
                e.visits as f32 / count as f32
            }
        })
    }
}

struct Episode {
    tree: Tree,
    actual: Option<Game>,
    environment: StdRng,
    search: StdRng,
    rows: Vec<[f32; RECORD]>,
}

impl Episode {
    fn new(args: &Args, id: usize) -> Self {
        let seed = args.seed.wrapping_add(id as u64);
        let (state, actual) = if let Some(level) = args.practice {
            (practice(seed, id % (level as usize + 1)), None)
        } else {
            let game = Game::new(seed, Start::Normal);
            (State::opening(&game), Some(game))
        };
        Self {
            tree: Tree::new(state),
            actual,
            environment: StdRng::seed_from_u64(seed ^ 0x48ac71),
            search: StdRng::seed_from_u64(seed ^ 0x5aa557ba),
            rows: vec![],
        }
    }

    fn advance(&mut self, explore: bool) -> bool {
        let pi = self.tree.policy();
        let root = &self.tree.nodes[0];
        let mut a = (0..4)
            .max_by(|&i, &j| {
                pi[i]
                    .total_cmp(&pi[j])
                    .then_with(|| root.edges[i].prior.total_cmp(&root.edges[j].prior))
            })
            .unwrap();
        if explore && self.rows.len() < 24 && self.search.random_bool(0.25) {
            let mut roll = self.search.random::<f32>();
            for (i, p) in pi.iter().enumerate() {
                roll -= p;
                if roll < 0. {
                    a = i;
                    break;
                }
            }
        }
        self.rows.push(record(root.x, pi));
        let d = Direction::ALL[a];
        let (s, status) = if let Some(game) = &mut self.actual {
            let (status, moved) = game.step(d);
            assert!(moved);
            let board = game.board();
            let hint = game.hint();
            let mut counter = root.state.counter;
            if status.is_in_progress() {
                counter = counter.after_move(board, hint);
            }
            (
                State {
                    board,
                    hint,
                    counter,
                },
                status,
            )
        } else {
            root.state.sample(d, &mut self.environment)
        };
        if status.is_terminal() {
            finish(&mut self.rows, s.board);
            return true;
        }
        self.tree = Tree::new(s);
        false
    }
}

/// Exchange only public observations and predictions with MLX. Each
/// packet has a u32 count, then 26 floats per leaf. Reply is 5 floats
/// per leaf (policy probabilities and value). Zero ends the stream.
fn main() -> io::Result<()> {
    let args = Args::parse();
    let mut input = io::stdin().lock();
    let mut output = BufWriter::new(io::stdout().lock());
    let mut replay = BufWriter::new(std::fs::File::create_new(&args.output)?);
    let mut started = args.batch.get().min(args.games.get());
    let mut active: Vec<_> = (0..started).map(|i| Episode::new(&args, i)).collect();
    let mut moves = 0;
    let mut hits = [0usize; 4];
    let mut response = Vec::new();
    while !active.is_empty() {
        for _ in 0..=args.simulations {
            let leaves: Vec<_> = active
                .par_iter_mut()
                .map(|g| g.tree.descend(&mut g.search))
                .collect();
            let batch: Vec<_> = leaves.into_iter().flatten().collect();
            if batch.is_empty() {
                continue;
            }
            output.write_all(&(batch.len() as u32).to_le_bytes())?;
            write_rows(&mut output, &batch)?;
            output.flush()?;
            response.resize(batch.len() * 20, 0u8);
            input.read_exact(&mut response)?;
            let mut chunks = response.as_chunks::<20>().0.iter();
            for g in &mut active {
                if g.tree.pending.is_some() {
                    let bytes = chunks.next().unwrap();
                    let y: [f32; 5] = std::array::from_fn(|i| {
                        f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
                    });
                    assert!(y.iter().all(|x| x.is_finite() && (0.0..=1.).contains(x)));
                    g.tree.receive(y, args.explore.then_some(&mut g.search));
                }
            }
        }
        let mut i = 0;
        while i < active.len() {
            if !active[i].advance(args.explore) {
                i += 1;
                continue;
            }
            let rows = &active[i].rows;
            moves += rows.len();
            for (j, count) in hits.iter_mut().enumerate() {
                *count += usize::from(rows[0][30] >= 12. + j as f32);
            }
            write_rows(&mut replay, rows)?;
            if started < args.games.get() {
                active[i] = Episode::new(&args, started);
                started += 1;
                i += 1;
            } else {
                active.swap_remove(i);
            }
        }
    }
    replay.flush()?;
    output.write_all(&0u32.to_le_bytes())?;
    output.flush()?;
    eprintln!(
        "practice={:?} games={} moves={moves} reached={hits:?}",
        args.practice, args.games
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use threes::{Block, Board};

    #[test]
    fn masks_blocked_moves_and_backs_up_without_negation() {
        let mut s = State::opening(&Game::new(31, Start::Normal));
        s.board = Board::default().spawn((0, 0), Block::B48);
        let mut tree = Tree::new(s);
        let mut rng = StdRng::seed_from_u64(123);
        for _ in 0..65 {
            assert!(tree.descend(&mut rng).is_some());
            tree.receive([0.9, 0.01, 0.08, 0.01, 0.75], None);
        }
        let root = &tree.nodes[0];
        assert_eq!(root.edges.iter().map(|e| e.visits).sum::<u32>(), 64);
        assert_eq!(tree.policy(), [0., 0.5, 0., 0.5]);
        for edge in &root.edges {
            assert_eq!(edge.total, 0.75 * edge.visits as f32);
        }
        assert!(root.edges[1].children.len() > 1);
        assert!(
            tree.nodes
                .iter()
                .skip(1)
                .any(|n| n.edges.iter().any(|e| e.visits > 0))
        );
    }

    #[test]
    fn always_takes_a_winning_swipe() {
        let mut state = practice(23, 0);
        state.board = Board::default()
            .spawn((1, 1), Block::B6144)
            .spawn((1, 0), Block::B6144);
        let mut tree = Tree::new(state);
        let mut rng = StdRng::seed_from_u64(111);
        tree.descend(&mut rng).unwrap();
        tree.receive([1., 0., 0., 0., 0.], Some(&mut rng));
        for _ in 0..4 {
            assert!(tree.descend(&mut rng).is_none());
        }
        let a = tree.policy().iter().position(|&p| p == 1.).unwrap();
        assert!(state.board.swipe(Direction::ALL[a]).is_won());
    }

    #[test]
    fn game_randomness_is_independent_of_simulations() {
        let args = Args::parse_from(["zero_search", "unused", "--seed", "17", "--games", "1"]);
        let mut short = Episode::new(&args, 0);
        let mut deep = Episode::new(&args, 0);
        // Run extra simulations on a copy of the live public position.
        let mut tree = Tree::new(deep.tree.nodes[0].state);
        for _ in 0..32 {
            if tree.descend(&mut deep.search).is_some() {
                tree.receive([0.25; 5], None);
            }
        }
        for g in [&mut short, &mut deep] {
            g.tree.descend(&mut g.search).unwrap();
            g.tree.receive([0.25; 5], None);
            assert!(!g.advance(false));
        }
        assert_eq!(short.tree.nodes[0].state, deep.tree.nodes[0].state);
    }
}
