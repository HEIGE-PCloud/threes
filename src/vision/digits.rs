//! Read the printed value on a neutral card. Digits shrink as the numbers grow.
use super::Patch;
use crate::Block;
use image::GenericImageView;

// Five columns per digit, in order from 0 to 9. Each row describes one band
// of the digit's bounding box. A narrow 1 fills nearly its whole box.
const DIGITS: [&[u8; 59]; 7] = [
    b".###. ##### .###. ##### .#.#. ##### ...#. ####. .###. .###.",
    b"##.## .#### ##.## ...#. .#.#. ##... ..#.. ...## .#.#. ##.##",
    b"#...# .#### #...# ..##. ##.#. ####. .##.. ...#. .#.#. #...#",
    b"#...# .#### ...## ...## ##.#. ...## ####. ..#.. .###. .####",
    b"#...# .#### .##.. ...## ##### ...## #...# .##.. #...# ..##.",
    b"##.## .#### ##... .##.. ...## ..##. ##.## .#... ##.## ..#..",
    b".###. .#### ##### ##... ...#. ##... .###. .#... .###. .#...",
];

pub(super) fn is_ink(pixel: image::Rgba<u8>) -> bool {
    let [r, g, b, _] = pixel.0;
    // Ordinary text is black. Highlighted text is gold.
    r.max(g).max(b) < 76 || (r > 195 && g > 178 && b < 165)
}

/// Find separate strokes by connectivity. Adjacent digits can overlap in x.
pub(super) fn read(patch: &Patch<'_>) -> Option<Block> {
    let (w, h) = patch.dimensions();
    let mut ink: Vec<bool> = patch.pixels().map(|(_, _, p)| is_ink(p)).collect();
    let mut value = 0;
    let mut points = Vec::new();
    // Scan left to right so components arrive in reading order.
    for x in 0..w {
        for y in 0..h {
            if !std::mem::take(&mut ink[(y * w + x) as usize]) {
                continue;
            }
            points.clear();
            points.push((x, y));
            let mut i = 0;
            let (mut right, mut top, mut bottom) = (x, y, y);
            while i < points.len() {
                let (px, py) = points[i];
                i += 1;
                right = right.max(px);
                top = top.min(py);
                bottom = bottom.max(py);
                for (nx, ny) in [
                    (px.wrapping_sub(1), py),
                    (px + 1, py),
                    (px, py.wrapping_sub(1)),
                    (px, py + 1),
                ] {
                    if nx < w && ny < h && std::mem::take(&mut ink[(ny * w + nx) as usize]) {
                        points.push((nx, ny));
                    }
                }
            }
            let height = bottom - top + 1;
            if height < (h / 4).max(7) {
                continue;
            }
            let width = right - x + 1;
            if width > height || width < 2 {
                return None;
            }
            let mut bins = [[0u32; 5]; 7];
            for &(px, py) in &points {
                let col = (px - x) * 5 / width;
                let row = (py - top) * 7 / height;
                bins[row as usize][col as usize] += 1;
            }
            let digit = match_digit(bins, width, height)?;
            value = value * 10 + digit;
            if value == 0 || value > 12288 {
                return None;
            }
        }
    }

    std::iter::successors(Some(Block::B12288), |block| block.previous())
        .find(|block| block.value() == value)
}

fn match_digit(bins: [[u32; 5]; 7], width: u32, height: u32) -> Option<i32> {
    let mut errors = [0; 10];
    let mut mirrored_one_errors = 0;
    for (row, counts) in bins.iter().enumerate() {
        for (col, count) in counts.iter().enumerate() {
            // Compare occupancy against the area of one of the 35 bins.
            let filled = count * 35 * 2 >= width * height;
            // At small sizes the stem of a 1 can land on either side of
            // its bounding box. Score both alignments over the whole glyph.
            let mirrored_one = DIGITS[row][6 + (4 - col)] == b'#';
            mirrored_one_errors += usize::from(filled != mirrored_one);
            for (digit, error) in errors.iter_mut().enumerate() {
                let expected = DIGITS[row][6 * digit + col] == b'#';
                *error += usize::from(filled != expected);
            }
        }
    }
    let narrow = width * 3 < height;
    if narrow {
        errors[1] = errors[1].min(mirrored_one_errors);
    }
    let (digit, &error) = errors.iter().enumerate().min_by_key(|(_, e)| **e)?;
    (error <= 9 && (digit == 1) == narrow).then_some(digit as i32)
}
