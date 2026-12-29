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
    let export = Command::new(env!("CARGO_BIN_EXE_train"))
        .current_dir(&root)
        .args([
            "replay",
            "--games",
            "1",
            "--depth",
            "1",
            "--export",
            "--resume",
            "run/round-001.bin",
        ])
        .output()
        .unwrap();
    assert!(export.status.success(), "{export:?}");
    let features = fs::read(root.join("replay/features.bin")).unwrap();
    let labels = fs::read(root.join("replay/labels.bin")).unwrap();
    assert_eq!(features.len() % (72 * 4), 0);
    assert!(!labels.is_empty());
    assert_eq!(labels.len() % (51 * 4), 0);
    let mut index = 1;
    for row in labels.as_chunks::<204>().0 {
        let words: Vec<_> = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        assert_eq!(words[0], index);
        index += 1;
        let action = words[1] as usize;
        assert!(action < 4);
        assert!((0.0..=1.0).contains(&f32::from_bits(words[2] as u32)));
        assert_ne!(words[3 + 12 * action], 0);
        for &slot in &words[3..] {
            if slot != 0 && slot != -1 {
                assert_eq!(slot, index);
                index += 1;
            }
        }
    }
    assert_eq!(index - 1, (features.len() / (72 * 4)) as i32);
    let bad = root.join("bad.bin");
    fs::write(&bad, &first[0..16]).unwrap();
    assert!(Network::load(&bad).is_err());
    let mut bytes = first;
    bytes[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&bad, bytes).unwrap();
    assert!(Network::load(&bad).is_err());
    fs::remove_dir_all(root).unwrap();
}
