use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use rayon::prelude::*;
use threes::{
    Start,
    agents::RandomAgent,
    evaluation::{evaluate, evaluate_parallel},
};

fn bench_evaluation(c: &mut Criterion) {
    let seeds: Vec<_> = (0..1000).map(|i| (i, i + 1000)).collect();

    let mut group = c.benchmark_group("evaluation");
    group.throughput(Throughput::Elements(seeds.len() as u64));

    group.bench_function("sequential", |b| {
        b.iter(|| {
            evaluate::<RandomAgent>(seeds.iter().copied(), Start::Normal, &()).collect::<Vec<_>>()
        })
    });

    group.bench_function("parallel", |b| {
        b.iter(|| {
            evaluate_parallel::<RandomAgent>(seeds.par_iter().copied(), Start::Normal, &())
                .collect::<Vec<_>>()
        })
    });

    group.finish();
}

criterion_group!(benches, bench_evaluation);
criterion_main!(benches);
