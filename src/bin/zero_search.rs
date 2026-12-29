//! Batched PUCT with stochastic outcomes. One pending leaf per game.
//! The tree samples from the public counter, never the environment RNG.
#[path = "zero_search/pipeline.rs"]
mod pipeline;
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

// Score search measures returns in board points all the way to the root.
// Normalize only for the local comparison against the PUCT exploration term.
const DISCOUNT: f32 = 0.98;
const SCORE_HEADER: &[u8] = b"THRSP01\n";

fn parse_discount(raw: &str) -> Result<f32, String> {
    raw.parse::<f32>()
        .ok()
        .filter(|g| (0.0..=1.0).contains(g))
        .ok_or_else(|| "discount must be between 0 and 1".into())
}

fn score_return(gain: f32, future: f32, discount: f32) -> f32 {
    gain + discount * future
}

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
    /// Learn from score deltas, without any handcrafted move logits.
    #[arg(long, conflicts_with = "practice")]
    score: bool,
    /// Network reports final board score. Back up undiscounted differences.
    #[arg(long, requires = "score")]
    final_score: bool,
    /// Discount for both gain targets and search backups.
    #[arg(long, requires="score", conflicts_with="final_score", default_value_t=DISCOUNT, value_parser=parse_discount)]
    discount: f32,
    /// Overlap CPU search jobs with GPU inference.
    #[arg(long)]
    pipeline: bool,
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
    points: u32,
    x: [f32; INPUT],
    edges: [Edge; 4],
    value: Option<f32>,
    win: Option<usize>,
}

impl Node {
    fn new(state: State, score: bool) -> Self {
        let win = if state.board.contains(threes::Block::B6144) {
            Direction::ALL
                .iter()
                .position(|&d| state.board.swipe(d).is_won())
        } else {
            None
        };
        Self {
            state,
            points: if score { state.board.score() } else { 0 },
            x: if score {
                state.masked_observation()
            } else {
                state.observation()
            },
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

    fn select(&self, score: bool, root: bool) -> usize {
        if score && root {
            // Spend one simulation on each legal swipe, including unlikely ones.
            if let Some((i, _)) = self
                .edges
                .iter()
                .enumerate()
                .filter(|(_, e)| e.prior > 0. && e.visits == 0)
                .max_by(|a, b| a.1.prior.total_cmp(&b.1.prior))
            {
                return i;
            }
        }
        let visits = self.edges.iter().map(|e| e.visits).sum::<u32>();
        let scale = (if score { 0.14 } else { 0.23 }) * ((visits + 1) as f32).sqrt();
        let points = if score {
            128. + self.points as f32 / 12.
        } else {
            0.
        };
        self.edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.prior > 0.)
            .map(|(i, e)| {
                let q = if e.visits == 0 {
                    self.value.unwrap() - if score { 0. } else { 0.015 }
                } else {
                    e.total / e.visits as f32
                };
                let q = if score { q / (q + points) } else { q };
                (i, q + scale * e.prior / (1. + e.visits as f32))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    }
}

struct Tree {
    nodes: Vec<Node>,
    path: Vec<(usize, usize, f32)>,
    score: bool,
    final_score: bool,
    discount: f32,
    pending: Option<usize>,
}

impl Tree {
    fn new(s: State, score: bool, final_score: bool, discount: f32) -> Self {
        Self {
            score,
            final_score,
            discount,
            nodes: vec![Node::new(s, score)],
            path: Vec::new(),
            pending: None,
        }
    }

    fn backup(&mut self, mut v: f32) {
        for (node, action, gain) in self.path.drain(..).rev() {
            if self.final_score {
                // Each ancestor sees predicted final points minus its own
                // board score. Telescoping gains count the path exactly once.
                v += gain;
            } else if self.score {
                v = score_return(gain, v, self.discount);
            }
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
                self.path.push((n, action, node.value.unwrap()));
                self.backup(if self.score { 0. } else { 1. });
                return None;
            }
            let a = node.select(self.score, n == 0);
            let (state, status) = node.state.sample(Direction::ALL[a], rng);
            let gain = if self.score {
                (state.board.score() - node.points) as f32
            } else {
                0.
            };
            self.path.push((n, a, gain));
            if status.is_terminal() {
                self.backup(f32::from(!self.score && status == BoardStatus::Won));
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
                    self.nodes.push(Node::new(state, self.score));
                    id
                }
            };
        }
    }

    fn receive(&mut self, response: [f32; 5], noise: Option<&mut StdRng>) {
        let n = self.pending.take().unwrap();
        let node = &mut self.nodes[n];
        node.expand(response);
        if self.final_score {
            // Final score cannot be lower than the score already on the board.
            node.value = Some((response[4] - node.points as f32).max(0.));
        }
        if self.score
            && let Some(a) = node.win
        {
            let board = node.state.board;
            node.value = Some((board.swipe(Direction::ALL[a]).score() - board.score()) as f32);
        }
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
    scores: Vec<u32>,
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
            tree: Tree::new(state, args.score, args.final_score, args.discount),
            scores: vec![],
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
        if self.tree.score {
            self.scores.push(root.points);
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
            if self.tree.score {
                self.scores.push(s.board.score());
            }
            finish(&mut self.rows, s.board);
            return true;
        }
        // Retain the node arena and path capacity, never the previous search statistics.
        self.tree.nodes.clear();
        self.tree.nodes.push(Node::new(s, self.tree.score));
        debug_assert!(self.tree.path.is_empty() && self.tree.pending.is_none());
        false
    }
}

// The two extra fields are labels only. Never send them across the inference bridge.
fn score_rows(rows: &[[f32; RECORD]], scores: &[u32], discount: f32) -> Vec<[f32; RECORD + 2]> {
    assert_eq!(scores.len(), rows.len() + 1);
    let mut result = vec![[0.; RECORD + 2]; rows.len()];
    let mut future = 0.;
    for i in (0..rows.len()).rev() {
        future = score_return((scores[i + 1] - scores[i]) as f32, future, discount);
        result[i][..RECORD].copy_from_slice(&rows[i]);
        result[i][RECORD] = scores[rows.len()] as f32;
        result[i][RECORD + 1] = future;
    }
    result
}

fn write_episode(replay: &mut impl Write, g: &Episode, hits: &mut [usize; 4]) -> io::Result<()> {
    for (j, count) in hits.iter_mut().enumerate() {
        *count += usize::from(g.rows[0][30] >= 12. + j as f32);
    }
    if g.tree.score {
        write_rows(replay, &score_rows(&g.rows, &g.scores, g.tree.discount))
    } else {
        write_rows(replay, &g.rows)
    }
}

fn decode(bytes: &[u8; 20], score: bool) -> io::Result<[f32; 5]> {
    let y: [f32; 5] =
        std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()));
    if !y[..4].iter().all(|x| (0.0..=1.).contains(x))
        || !y[4].is_finite()
        || y[4] < 0.
        || (!score && y[4] > 1.)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid prediction",
        ));
    }
    Ok(y)
}

fn exchange(
    input: &mut impl Read,
    output: &mut impl Write,
    packet: &mut [u8],
    response: &mut Vec<u8>,
    count: usize,
) -> io::Result<()> {
    debug_assert_eq!(packet.len(), 4 + count * INPUT * 4);
    packet[..4].copy_from_slice(&(count as u32).to_le_bytes());
    output.write_all(packet)?;
    output.flush()?;
    response.resize(count * 20, 0);
    input.read_exact(response)
}

/// Exchange only public observations and predictions with MLX. Each
/// packet has a u32 count, then 26 floats per leaf. Reply is 5 floats
/// per leaf (policy probabilities and value). Zero ends the stream.
fn main() -> io::Result<()> {
    let args = Args::parse();
    if args.score && (1..4).contains(&args.simulations) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "score search needs at least four simulations or zero for policy only",
        ));
    }
    let mut input = io::stdin().lock();
    let mut output = BufWriter::new(io::stdout().lock());
    let mut replay = BufWriter::new(std::fs::File::create_new(&args.output)?);
    if args.score {
        replay.write_all(SCORE_HEADER)?;
    }
    if args.pipeline {
        pipeline::run(&args, &mut input, &mut output, &mut replay)?;
    } else {
        synchronous(&args, &mut input, &mut output, &mut replay)?;
    }
    replay.flush()?;
    output.write_all(&0u32.to_le_bytes())?;
    output.flush()
}

fn synchronous(
    args: &Args,
    input: &mut impl Read,
    output: &mut impl Write,
    replay: &mut impl Write,
) -> io::Result<()> {
    let mut started = args.batch.get().min(args.games.get());
    let mut active: Vec<_> = (0..started).map(|i| Episode::new(args, i)).collect();
    let mut moves = 0;
    let mut hits = [0usize; 4];
    // Reuse the buffers for the whole run, including when the batch shrinks.
    let mut response = Vec::new();
    let mut leaves = Vec::with_capacity(started);
    let mut packet = Vec::with_capacity(4 + started * INPUT * 4);
    while !active.is_empty() {
        for _ in 0..=args.simulations {
            active
                .par_iter_mut()
                .map(|g| g.tree.descend(&mut g.search))
                .collect_into_vec(&mut leaves);
            packet.clear();
            packet.extend_from_slice(&[0; 4]);
            for x in leaves.iter().flatten() {
                for v in x {
                    packet.extend_from_slice(&v.to_le_bytes());
                }
            }
            let count = (packet.len() - 4) / (INPUT * 4);
            if count == 0 {
                continue;
            }
            exchange(input, output, &mut packet, &mut response, count)?;
            let mut chunks = response.as_chunks::<20>().0.iter();
            for g in &mut active {
                if g.tree.pending.is_some() {
                    let bytes = chunks.next().unwrap();
                    let y = decode(bytes, args.score)?;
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
            moves += active[i].rows.len();
            write_episode(replay, &active[i], &mut hits)?;
            if started < args.games.get() {
                active[i] = Episode::new(args, started);
                started += 1;
                i += 1;
            } else {
                active.swap_remove(i);
            }
        }
    }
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
    fn score_search_covers_the_root_even_with_a_peaked_policy() {
        let s = State::opening(&Game::new(31, Start::Normal));
        let mut tree = Tree::new(s, true, false, DISCOUNT);
        let mut rng = StdRng::seed_from_u64(13);
        let x = tree.descend(&mut rng).unwrap();
        let legal = Direction::ALL.map(|d| s.board.swipe(d) != s.board);
        for i in 0..4 {
            assert_eq!(x[22 + i], if legal[i] { 0. } else { BLOCKED });
        }
        tree.receive([1., 0., 0., 0., 10.], None);
        for _ in 0..legal.iter().filter(|&&x| x).count() {
            if tree.descend(&mut rng).is_some() {
                tree.receive([0.25, 0.25, 0.25, 0.25, 100.], None);
            }
        }
        assert_eq!(
            tree.nodes[0].edges.each_ref().map(|e| e.visits),
            legal.map(u32::from)
        );
    }

    #[test]
    fn final_score_is_undiscounted_and_relative_to_each_board() {
        let s = State::opening(&Game::new(71, Start::Normal));
        let mut tree = Tree::new(s, true, true, DISCOUNT);
        let mut rng = StdRng::seed_from_u64(17);
        // Expand the root and one child, each predicting a final score of 3000.
        for _ in 0..2 {
            tree.descend(&mut rng).unwrap();
            tree.receive([0.25, 0.25, 0.25, 0.25, 3000.], None);
        }
        let expected = 3000. - s.board.score() as f32;
        assert_eq!(tree.nodes[0].value, Some(expected));
        assert_eq!(
            tree.nodes[0].edges.iter().map(|e| e.total).sum::<f32>(),
            expected
        );
        tree.path = vec![(0, 0, 3.), (1, 1, 9.)];
        tree.backup(0.);
        assert_eq!(
            tree.nodes[0].edges.iter().map(|e| e.total).sum::<f32>(),
            expected + 12.
        );
    }

    #[test]
    fn score_labels_and_backups_count_each_gain_once() {
        for gamma in [0., 0.9, DISCOUNT, 0.995, 1.] {
            let rows = score_rows(&[[0.; RECORD]; 2], &[15, 18, 27], gamma);
            let mut tree = Tree::new(
                State::opening(&Game::new(31, Start::Normal)),
                true,
                false,
                gamma,
            );
            tree.path = vec![(0, 0, 3.), (0, 1, 9.)];
            tree.backup(0.);
            assert_eq!(rows[0][32], 27.);
            assert_eq!(rows[0][33], 3. + gamma * 9.);
            assert_eq!(rows[1][33], 9.);
            for (i, r) in rows.iter().enumerate() {
                assert_eq!(tree.nodes[0].edges[i].total, r[33]);
            }
        }
    }

    #[test]
    fn masks_blocked_moves_and_backs_up_without_negation() {
        let mut s = State::opening(&Game::new(31, Start::Normal));
        s.board = Board::default().spawn((0, 0), Block::B48);
        let mut tree = Tree::new(s, false, false, DISCOUNT);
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
        let mut tree = Tree::new(state, false, false, DISCOUNT);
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
        let mut tree = Tree::new(deep.tree.nodes[0].state, false, false, DISCOUNT);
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
