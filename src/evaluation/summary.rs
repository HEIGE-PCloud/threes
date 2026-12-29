use std::{collections::BTreeMap, fmt};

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

impl EvaluationSummary {
    /// Only merging two 6,144 tiles ends the game in a win.
    pub fn wins(&self) -> usize {
        self.largest_blocks
            .get(&Block::B12288)
            .copied()
            .unwrap_or(0)
    }

    pub fn win_rate(&self) -> f64 {
        self.wins() as f64 / self.episodes as f64
    }
}

impl fmt::Display for EvaluationSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Wins (12288) {}/{} ({:.4}%)",
            self.wins(),
            self.episodes,
            self.win_rate() * 100.
        )?;
        let scores = self.scores;
        let moves = self.moves;
        writeln!(f, "{:12} {:>12} {:>12}", "", "Score", "Moves")?;
        for (label, score, count) in [
            ("Mean", scores.mean, moves.mean),
            ("Std dev", scores.std_dev, moves.std_dev),
            ("Min", scores.min, moves.min),
            ("P10", scores.p10, moves.p10),
            ("Median", scores.median, moves.median),
            ("P90", scores.p90, moves.p90),
            ("Max", scores.max, moves.max),
        ] {
            writeln!(f, "{label:12} {score:12.2} {count:12.2}")?;
        }

        writeln!(f, "\nLargest block distribution")?;
        writeln!(
            f,
            "{:>6} {:>10} {:>10} {:>10}",
            "Block", "Count", "Exact", "At least"
        )?;
        // Keep enough digits to show even a single occurrence in a large batch.
        let precision = ((self.episodes as f64).log10().ceil() as usize)
            .saturating_sub(2)
            .max(2);
        let percent = |count: usize| 100.0 * count as f64 / self.episodes as f64;
        let mut reached = self.episodes;
        for (block, &count) in &self.largest_blocks {
            writeln!(
                f,
                "{:6} {count:10} {:9.precision$}% {:9.precision$}%",
                block.value(),
                percent(count),
                percent(reached)
            )?;
            reached -= count;
        }
        Ok(())
    }
}
