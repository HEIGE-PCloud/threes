use std::collections::BTreeMap;

use super::EpisodeResult;
use crate::game::Block;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Statistics {
    pub mean: f64,
    /// Population standard deviation of this batch.
    pub std_dev: f64,
    pub min: f64,
    pub p10: f64,
    pub median: f64,
    pub p90: f64,
    pub max: f64,
}

impl Statistics {
    /// Sorts the supplied values in place. Empty or non-finite data returns None.
    /// Percentiles interpolate between adjacent observations at rank p * (n - 1).
    pub fn new(mut values: Vec<f64>) -> Option<Self> {
        if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
            return None;
        }
        values.sort_unstable_by(f64::total_cmp);

        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let percentile = |p: f64| {
            let rank = p * (n - 1.0);
            let lower = values[rank.floor() as usize];
            let upper = values[rank.ceil() as usize];
            lower + (upper - lower) * rank.fract()
        };

        Some(Self {
            mean,
            std_dev: variance.sqrt(),
            min: values[0],
            p10: percentile(0.1),
            median: percentile(0.5),
            p90: percentile(0.9),
            max: values[values.len() - 1],
        })
    }
}

#[derive(Debug, PartialEq)]
pub struct EvaluationSummary {
    pub episodes: usize,
    pub scores: Statistics,
    pub moves: Statistics,
    /// Number of games ending with each block as their largest.
    pub largest_blocks: BTreeMap<Block, usize>,
}

/// Summarize a batch without reordering the results. An empty batch returns None.
pub fn summarize(results: &[EpisodeResult]) -> Option<EvaluationSummary> {
    let scores = Statistics::new(results.iter().map(|r| r.score as f64).collect())?;
    let moves = Statistics::new(results.iter().map(|r| r.moves as f64).collect())?;
    let mut largest_blocks = BTreeMap::new();
    for result in results {
        *largest_blocks.entry(result.largest_block).or_default() += 1;
    }

    Some(EvaluationSummary {
        episodes: results.len(),
        scores,
        moves,
        largest_blocks,
    })
}
