use std::{fs, process::Command};
use threes::agents::policy::Network;

#[test]
fn training_can_resume_exactly_and_play_a_seeded_batch() {
    let root = std::env::temp_dir().join(format!("threes-policy-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let train = |name: &str, args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_train"))
            .current_dir(&root)
            .args([name, "--games", "2", "--depth", "1", "--epochs", "1"])
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output);
    };
    train("run", &["--rounds", "2", "--validation-games", "2"]);
    let overlap = Command::new(env!("CARGO_BIN_EXE_train"))
        .current_dir(&root)
        .args([
            "overlap",
            "--games",
            "2",
            "--rounds",
            "2",
            "--validation-games",
            "1",
            "--validation-seed",
            "3",
        ])
        .output()
        .unwrap();
    assert!(!overlap.status.success());
    assert!(!root.join("overlap").exists());
    train(
        "resume",
        &[
            "--rounds",
            "1",
            "--seed",
            "2",
            "--resume",
            "run/round-001.bin",
        ],
    );
    let first = fs::read(root.join("run/round-001.bin")).unwrap();
    let second = fs::read(root.join("run/round-002.bin")).unwrap();
    let best = fs::read(root.join("run/best.bin")).unwrap();
    assert!(first == best || second == best);
    assert_ne!(first, second);
    assert_eq!(second, fs::read(root.join("resume/round-001.bin")).unwrap());
    let output = Command::new(env!("CARGO_BIN_EXE_evaluate"))
        .current_dir(&root)
        .args([
            "--games",
            "1",
            "learned",
            "run/round-002.bin",
            "--count-cards",
            "--depth",
            "1",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output);
    let bad = root.join("bad.bin");
    fs::write(&bad, &first[0..16]).unwrap();
    assert!(Network::load(&bad).is_err());
    let mut bytes = first;
    bytes[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&bad, bytes).unwrap();
    assert!(Network::load(&bad).is_err());
    fs::remove_dir_all(root).unwrap();
}
