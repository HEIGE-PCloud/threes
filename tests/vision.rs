use image::{GenericImageView, Rgba, RgbaImage};
use threes::{
    Block, Hint, board,
    vision::{crop, recognize},
};

#[test]
fn extracts_cells_in_board_order_and_keeps_hint_separate() {
    // Put distinct markers in the number regions without storing a phone screenshot.
    let mut frame = RgbaImage::new(662, 1458);
    for (row, y) in [584, 742, 899, 1057].into_iter().enumerate() {
        for (col, x) in [154, 272, 390, 508].into_iter().enumerate() {
            frame.put_pixel(x, y, Rgba([row as u8, col as u8, 0, 255]));
        }
    }
    let hint = Rgba([237, 112, 131, 255]);
    frame.put_pixel(331, 337, hint);

    let crops = crop(&frame).unwrap();
    for (row, cells) in crops.cells.iter().enumerate() {
        for (col, cell) in cells.iter().enumerate() {
            assert_eq!(cell.dimensions(), (98, 80));
            assert_eq!(cell.get_pixel(49, 40), Rgba([row as u8, col as u8, 0, 255]));
        }
    }
    assert_eq!(crops.hint.get_pixel(120, 62), hint);
}

#[test]
fn rejects_unrecognized_frame_sizes_before_cropping() {
    assert!(crop(&RgbaImage::new(331, 729)).is_err());
    assert!(crop(&RgbaImage::new(662, 1500)).is_err());
}

#[test]
fn saves_each_crop_as_a_separate_png() {
    let frame = RgbaImage::from_fn(662, 1458, |x, y| Rgba([x as u8, y as u8, 0, 255]));
    let crops = crop(&frame).unwrap();
    let output = std::env::temp_dir().join(format!("threes-crops-{}", rand::random::<u64>()));
    crops.save(&output).unwrap();

    let read = |name: &str| image::open(output.join(name)).unwrap().into_rgba8();
    for (row, cells) in crops.cells.iter().enumerate() {
        for (col, cell) in cells.iter().enumerate() {
            assert_eq!(read(&format!("cell-{row}-{col}.png")), cell.to_image());
        }
    }
    assert_eq!(read("hint.png"), crops.hint.to_image());
    std::fs::remove_dir_all(output).unwrap();
}

const BLUE: Rgba<u8> = Rgba([128, 201, 250, 255]);
const RED: Rgba<u8> = Rgba([237, 112, 131, 255]);
const GREY: Rgba<u8> = Rgba([143, 149, 166, 255]);
const DARK: Rgba<u8> = Rgba([26, 23, 38, 255]);

fn paint(frame: &mut RgbaImage, x: u32, y: u32, w: u32, h: u32, color: Rgba<u8>) {
    for i in x..x + w {
        for j in y..y + h {
            frame.put_pixel(i, j, color);
        }
    }
}

// A synthetic numeral with the same proportions at two different scales.
fn six(frame: &mut RgbaImage, x: u32, y: u32, size: u32, ink: Rgba<u8>) {
    let rows = [
        "...##", "..##.", ".##..", "#####", "##..#", "##..#", ".###.",
    ];
    for (row, line) in rows.iter().enumerate() {
        for (col, c) in line.chars().enumerate() {
            if c == '#' {
                paint(
                    frame,
                    x + size * col as u32,
                    y + size * row as u32,
                    size,
                    size,
                    ink,
                );
            }
        }
    }
}

fn sample_frame() -> RgbaImage {
    let mut frame = RgbaImage::from_pixel(662, 1458, DARK);
    paint(&mut frame, 105, 544, 98, 80, BLUE);
    paint(&mut frame, 341, 702, 98, 80, RED);
    paint(&mut frame, 459, 1017, 98, 80, GREY);
    six(&mut frame, 493, 1029, 6, Rgba([255, 224, 118, 255]));
    frame
}

#[test]
fn reads_cells_and_all_three_ordinary_hints() {
    let mut frame = sample_frame();
    let expected = board![
        1, _, _, _;
        _, _, 2, _;
        _, _, _, _;
        _, _, _, 6;
    ];
    for (color, block) in [(BLUE, Block::B1), (RED, Block::B2), (GREY, Block::B3)] {
        paint(&mut frame, 306, 311, 50, 59, color);
        // A dark pixel at a rounded corner isn't a printed bonus digit.
        frame.put_pixel(308, 313, DARK);
        assert_eq!(recognize(&frame).unwrap(), (expected, Hint::new(block)));
    }
}

#[test]
fn reads_192_with_either_alignment_of_the_narrow_one() {
    let mut frame = sample_frame();
    paint(&mut frame, 306, 311, 50, 59, BLUE);
    let ink = Rgba([0, 0, 0, 255]);
    // Both 1s have an 8 x 36 bounding box. Rounding at the two different
    // screen positions puts the stem on opposite sides of the box.
    for (x, y, stem) in [(223, 544, 2), (105, 702, 1)] {
        paint(&mut frame, x, y, 98, 80, GREY);
        let (x, y) = (x + 20, y + 11);
        paint(&mut frame, x, y, 8, 3, ink);
        paint(&mut frame, x + stem, y, 6, 36, ink);
        for (row, line) in [
            ".###. .###.",
            "#..## #..##",
            "#..## ...##",
            "##### ..##.",
            "..##. .##..",
            ".##.. ##...",
            ".#... #####",
        ]
        .iter()
        .enumerate()
        {
            for (col, byte) in line.bytes().enumerate() {
                if byte == b'#' {
                    paint(
                        &mut frame,
                        x + 13 + 4 * col as u32,
                        y + 5 * row as u32,
                        4,
                        5,
                        ink,
                    );
                }
            }
        }
    }
    let (board, hint) = recognize(&frame).unwrap();
    assert_eq!(board.cell((0, 1)), Some(Block::B192));
    assert_eq!(board.cell((1, 0)), Some(Block::B192));
    assert_eq!(hint, Hint::new(Block::B1));
}

// A 768 wing can cover about 13 of the 98 columns in an adjacent slot.
const WING: Rgba<u8> = Rgba([48, 109, 137, 255]);

#[test]
fn reads_an_empty_slot_with_wings_over_either_edge() {
    let mut frame = sample_frame();
    paint(&mut frame, 306, 311, 50, 59, BLUE);
    let expected = recognize(&frame).unwrap();
    for (left, right) in [(true, false), (false, true), (true, true)] {
        let mut obscured = frame.clone();
        if left {
            paint(&mut obscured, 223, 552, 13, 64, WING);
        }
        if right {
            paint(&mut obscured, 223 + 98 - 13, 552, 13, 64, WING);
        }
        assert_eq!(recognize(&obscured).unwrap(), expected);
    }
}

#[test]
fn still_rejects_an_obscured_center_or_a_partial_card() {
    for (offset, color) in [
        (42, WING),
        (0, BLUE),
        (85, RED),
        (0, GREY),
        (0, Rgba([0, 0, 0, 0])),
    ] {
        let mut frame = sample_frame();
        paint(&mut frame, 306, 311, 50, 59, BLUE);
        paint(&mut frame, 223 + offset, 552, 13, 64, color);
        let error = recognize(&frame).unwrap_err();
        assert!(error.contains("(0, 1): partly obscured cell"), "{error}");
    }
}

#[test]
fn reads_printed_bonus_and_rejects_inconsistent_candidates() {
    let mut frame = sample_frame();
    paint(&mut frame, 306, 311, 50, 59, GREY);
    six(&mut frame, 323, 325, 3, Rgba([0, 0, 0, 255]));
    assert_eq!(recognize(&frame).unwrap().1, Hint::new(Block::B6));
    paint(&mut frame, 370, 311, 50, 59, RED);
    assert!(recognize(&frame).is_err());
}

#[test]
fn rejects_missing_hint_and_unreadable_tiles() {
    let mut frame = sample_frame();
    assert!(recognize(&frame).is_err());
    paint(&mut frame, 306, 311, 50, 59, BLUE);
    paint(&mut frame, 223, 859, 98, 80, GREY);
    assert!(recognize(&frame).unwrap_err().contains("(2, 1)"));
}
