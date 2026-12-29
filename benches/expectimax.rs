//! Search cost on a fixed history. Run with
//! `cargo bench --bench expectimax` or add `-- --profile-time 10` to sample.
use std::{hint::black_box, num::NonZeroUsize};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use threes::{
    Board, Game, Hint, Start,
    agents::{Agent, ExpectimaxAgent, ExpectimaxConfig, GreedyAgent, GreedyConfig, Heuristic},
};

// Replay a contiguous history so the counter sees the opening deal and every
// hint. Generate it outside the timed loop with a policy independent of search.
fn history() -> Vec<(Board, Hint)> {
    let mut game = Game::new(2_000_000, Start::Normal);
    let mut player = GreedyAgent::new(
        0,
        &GreedyConfig {
            heuristic: Heuristic::Balanced,
            use_hint: true,
            ..Default::default()
        },
    );
    let mut history = Vec::new();
    for _ in 0..96 {
        let (board, hint) = (game.board(), game.hint());
        history.push((board, hint));
        if game.step(player.act(board, hint)).0.is_terminal() {
            break;
        }
    }
    history
}

fn bench_expectimax(c: &mut Criterion) {
    let history = history();
    let mut group = c.benchmark_group("expectimax");
    group.throughput(Throughput::Elements(history.len() as u64));
    group.bench_function("balanced", |b| {
        b.iter(|| {
            for (board, _) in &history {
                black_box(Heuristic::Balanced.evaluate(board));
            }
        })
    });
    for (depth, parallel_depth, cache, iterative_deepening) in [
        (2, 0, false, false),
        (3, 0, false, false),
        (2, 2, false, false),
        (3, 2, false, false),
        (3, 0, true, false),
        (3, 2, true, false),
        (3, 2, true, true),
    ] {
        let config = ExpectimaxConfig {
            depth: NonZeroUsize::new(depth).unwrap(),
            parallel_depth,
            cache,
            iterative_deepening,
            time_ms: None,
            count_cards: true,
            heuristic: Heuristic::Balanced,
        };
        let mut name = format!("counted-depth-{depth}");
        if parallel_depth > 0 {
            name.push_str(&format!("-parallel-{parallel_depth}"));
        }
        if cache {
            name.push_str("-cached");
        }
        if iterative_deepening {
            name.push_str("-iterative");
        }
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut agent = ExpectimaxAgent::new(0, &config);
                for &(board, hint) in &history {
                    black_box(agent.act(board, hint));
                }
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_expectimax);
criterion_main!(benches);
