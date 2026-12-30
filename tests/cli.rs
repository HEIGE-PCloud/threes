use std::{num::NonZeroUsize, process::Command};
use threes::{
    Start,
    agents::{
        ExpectimaxAgent, ExpectimaxConfig, GreedyAgent, GreedyConfig, Heuristic, RandomAgent,
        TieBreaking,
    },
    evaluation::{evaluate, play_episode, summarize},
};

fn evaluate_cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_evaluate"))
}

#[test]
fn each_binary_has_its_own_help() {
    for (binary, name) in [
        (env!("CARGO_BIN_EXE_play"), "play"),
        (env!("CARGO_BIN_EXE_evaluate"), "evaluate"),
        (env!("CARGO_BIN_EXE_iphone"), "iphone"),
    ] {
        let output = Command::new(binary).arg("--help").output().unwrap();
        assert!(output.status.success(), "{name} --help failed");
        let help = String::from_utf8(output.stdout).unwrap();
        let usage = help
            .lines()
            .find_map(|line| line.strip_prefix("Usage: "))
            .unwrap();
        assert_eq!(usage.split_whitespace().next(), Some(name));
    }
}

#[test]
fn cli_uses_the_requested_seed_and_the_next_range_for_agents() {
    let output = evaluate_cli()
        .args(["--agent", "random", "--games", "1", "--seed", "42"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let report = String::from_utf8(output.stdout).unwrap();
    let expected = play_episode::<RandomAgent>(42, 43, Start::Normal, &());
    let mean = report
        .lines()
        .find(|line| line.starts_with("Mean"))
        .unwrap();
    assert_eq!(
        mean.split_whitespace().collect::<Vec<_>>().join(" "),
        format!("Mean {}.00 {}.00", expected.score, expected.moves)
    );
    let row = report.lines().last().unwrap();
    assert_eq!(
        row.split_whitespace().collect::<Vec<_>>().join(" "),
        format!("{} 1 100.00% 100.00%", expected.largest_block.value())
    );
}

#[test]
fn cli_rejects_empty_batches_and_unknown_agents() {
    for args in [["--games", "0"], ["--agent", "unknown"]] {
        let output = evaluate_cli().args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
}

const HEURISTICS: [(&str, Heuristic); 6] = [
    ("score", Heuristic::Score),
    ("empty-cells", Heuristic::EmptyCells),
    ("snake-linear", Heuristic::SnakeLinear),
    ("snake-exponential", Heuristic::SnakeExponential),
    ("merge-potential", Heuristic::MergePotential),
    ("balanced", Heuristic::Balanced),
];

#[test]
fn greedy_subcommand_applies_its_config_and_accepts_global_options_on_either_side() {
    for (name, heuristic) in HEURISTICS {
        for (mode, tie_breaking) in [
            ("deterministic", TieBreaking::Deterministic),
            ("random", TieBreaking::Random),
        ] {
            let output = evaluate_cli()
                .args([
                    "--games",
                    "5",
                    "greedy",
                    "--use-hint",
                    "--heuristic",
                    name,
                    "--tie-breaking",
                    mode,
                    "--seed",
                    "42",
                ])
                .output()
                .unwrap();
            assert!(output.status.success());
            let report = String::from_utf8(output.stdout).unwrap();
            let config = GreedyConfig {
                heuristic,
                tie_breaking,
                use_hint: true,
            };
            let results: Vec<_> =
                evaluate::<GreedyAgent>((42..47).map(|i| (i, i + 5)), Start::Normal, &config)
                    .collect();
            let summary = summarize(&results).unwrap();
            let mean = report
                .lines()
                .find(|line| line.starts_with("Mean"))
                .unwrap();
            assert_eq!(
                mean.split_whitespace().collect::<Vec<_>>().join(" "),
                format!("Mean {:.2} {:.2}", summary.scores.mean, summary.moves.mean)
            );
        }
    }
}

#[test]
fn cli_applies_depth_and_heuristic_and_rejects_zero_depth() {
    let output = evaluate_cli()
        .args([
            "--games",
            "1",
            "expectimax",
            "--parallel-depth",
            "2",
            "--depth",
            "1",
            "--heuristic",
            "empty-cells",
            "--count-cards",
            "--cache",
            "--iterative-deepening",
            "--seed",
            "42",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("Count cards true"));
    assert!(report.contains("Cache     true"));
    assert!(report.contains("Iterative deepening true"));
    assert!(report.contains("Parallel depth 2"));
    let config = ExpectimaxConfig {
        depth: NonZeroUsize::MIN,
        parallel_depth: 2,
        cache: true,
        iterative_deepening: true,
        time_ms: None,
        heuristic: Heuristic::EmptyCells,
        count_cards: true,
    };
    let result = play_episode::<ExpectimaxAgent>(42, 43, Start::Normal, &config);
    let mean = report
        .lines()
        .find(|line| line.starts_with("Mean"))
        .unwrap();
    assert_eq!(
        mean.split_whitespace().collect::<Vec<_>>().join(" "),
        format!("Mean {}.00 {}.00", result.score, result.moves)
    );
    let invalid = evaluate_cli()
        .args(["expectimax", "--depth", "0", "--games", "1"])
        .output()
        .unwrap();
    assert_eq!(invalid.status.code(), Some(2));
}

#[test]
fn a_positive_time_budget_enables_iterative_deepening() {
    let run = |ms: &str| {
        evaluate_cli()
            .args([
                "expectimax",
                "--games",
                "1",
                "--depth",
                "1",
                "--time-ms",
                ms,
            ])
            .output()
            .unwrap()
    };
    assert_eq!(run("0").status.code(), Some(2));
    let output = run("1000");
    assert!(output.status.success());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("Iterative deepening true"));
    assert!(report.contains("Time per move 1000 ms"));
}

#[test]
fn fast_expectimax_depth_modes_and_probability_bounds() {
    for args in [
        vec!["--depth", "3", "--depth-cap", "2"],
        vec!["--depth", "0"],
        vec!["--depth-cap", "0"],
        vec!["--cutoff", "NaN"],
        vec!["--cutoff", "1.01"],
    ] {
        let output = evaluate_cli()
            .args(["fast-expectimax", "--games", "1"])
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
    // One extra swipe is the same horizon as fixed depth two.
    let run = |option, n| {
        let output = evaluate_cli()
            .args([
                "--games",
                "3",
                "fast-expectimax",
                option,
                n,
                "--cutoff",
                "0",
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        let report = String::from_utf8(output.stdout).unwrap();
        report.split_once("Episodes").unwrap().1.to_owned()
    };
    assert_eq!(run("--depth-cap", "1"), run("--depth", "2"));
}
