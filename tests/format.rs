use threes::board;

#[test]
fn debug_print() {
    let board = board![
      1, 2, 3, 6;
      12, 24, 48, 96;
      192, 384, 768, 1536;
      3072, 6144, 12288, _;
    ];
    let actual = format!("{board:?}");
    let expected = "
[     1      2      3      6 ]
[    12     24     48     96 ]
[   192    384    768   1536 ]
[  3072   6144  12288      _ ]";

    assert_eq!(actual, expected);
}
