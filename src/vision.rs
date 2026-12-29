//! Locate the board and next-card hint in an iPhone Mirroring screenshot.

mod digits;
use crate::{Block, Board, Cell, Hint};
use image::{GenericImageView, RgbaImage, SubImage};
use std::{fs, path::Path};

type Patch<'a> = SubImage<&'a RgbaImage>;

/// Borrow the pixels from the screenshot until we need to export them.
pub struct Crops<'a> {
    pub cells: [[Patch<'a>; Board::COLS]; Board::ROWS],
    pub hint: Patch<'a>,
}

/// Fixed layout measured on a 662 × 1458 frame. Coordinates start at the top left.
pub fn crop(image: &RgbaImage) -> Result<Crops<'_>, String> {
    let (width, height) = image.dimensions();
    if (width, height) != (662, 1458) {
        return Err(format!(
            "expected a 662x1458 screenshot, got {width}x{height}"
        ));
    }

    // Keep the digits and background, leaving out the animated faces below.
    let lefts = [105, 223, 341, 459];
    let tops = [544, 702, 859, 1017];
    let cells = tops.map(|y| lefts.map(|x| image.view(x, y, 98, 80)));

    // Leave room on either side of the center for bonus hints.
    let hint = image.view(211, 275, 240, 124);
    Ok(Crops { cells, hint })
}

impl Crops<'_> {
    /// Export one PNG per cell in row-column order and a separate hint.png.
    pub fn save(&self, output: &Path) -> image::ImageResult<()> {
        fs::create_dir_all(output)?;
        for (row, cells) in self.cells.iter().enumerate() {
            for (col, cell) in cells.iter().enumerate() {
                let path = output.join(format!("cell-{row}-{col}.png"));
                cell.to_image().save(path)?;
            }
        }
        self.hint.to_image().save(output.join("hint.png"))?;
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Color {
    Empty,
    Blue,
    Red,
    Neutral,
}

// Allow some variation between the screenshot's color profile and live RGB.
fn color(pixel: image::Rgba<u8>) -> Option<Color> {
    let [r, g, b, a] = pixel.0;
    if a < 220 {
        return None;
    }
    match (r, g, b) {
        (0..=38, 0..=35, 24..=52) => Some(Color::Empty),
        (50..=155, 165..=225, 220..=255) => Some(Color::Blue),
        (205..=255, 65..=148, 86..=165) => Some(Color::Red),
        (120..=170, 128..=178, 145..=195) => Some(Color::Neutral),
        _ => None,
    }
}

// A 768's teal wings can reach about 13 pixels into either side of a
// 98-pixel slot. Only discount that color near the sides, never in the center.
fn wing_pixels(cell: &Patch<'_>) -> u32 {
    const MARGIN: u32 = 16;
    [0, cell.width() - MARGIN]
        .into_iter()
        .map(|x| {
            cell.view(x, 0, MARGIN, cell.height())
                .pixels()
                .filter(|(_, _, pixel)| {
                    matches!(pixel.0, [20..=85, 80..=145, 105..=180, 220..=255])
                })
                .count() as u32
        })
        .sum()
}

fn read_cell(cell: &Patch<'_>) -> Result<Cell, &'static str> {
    let mut counts = [0; 4];
    for (_, _, pixel) in cell.pixels() {
        if let Some(c) = color(pixel) {
            counts[c as usize] += 1;
        }
    }
    let background = [Color::Empty, Color::Blue, Color::Red, Color::Neutral]
        .into_iter()
        .max_by_key(|c| counts[*c as usize])
        .unwrap();
    let area = cell.width() * cell.height();
    match background {
        Color::Empty if counts[background as usize] * 10 >= 9 * area => Ok(None),
        _ if counts[background as usize] * 4 < area => Err("unknown background"),
        Color::Blue => Ok(Some(Block::B1)),
        Color::Red => Ok(Some(Block::B2)),
        Color::Neutral => {
            // Stay inside the card edges and above any animated facial features.
            let digits = cell.view(3, 0, 92, 68);
            digits::read(&digits)
                .filter(|&b| b >= Block::B3)
                .map(Some)
                .ok_or("unreadable digits")
        }
        // For this fallback, require almost the entire crop to be explained
        // by the empty background and the neighboring wings.
        Color::Empty if (counts[background as usize] + wing_pixels(cell)) * 100 >= 98 * area => {
            Ok(None)
        }
        Color::Empty => Err("partly obscured cell"),
    }
}

fn read_hint(hint: &Patch<'_>) -> Option<Hint> {
    // A run of columns with enough colored pixels is a card face.
    let face_color = |x, y| color(hint.get_pixel(x, y)).filter(|c| *c != Color::Empty);
    let mut left = None;
    let mut cards = Vec::new();
    for x in 0..=hint.width() {
        if x < hint.width()
            && (0..hint.height())
                .filter(|&y| face_color(x, y).is_some())
                .count()
                >= 15
        {
            left.get_or_insert(x);
            continue;
        }
        let Some(start) = left.take() else { continue };
        let width = x - start;
        if width < 14 {
            continue;
        }
        let center = start + width / 2;
        let mut ys = (0..hint.height()).filter(|&y| face_color(center, y).is_some());
        let top = ys.next()?;
        let height = ys.next_back()? - top + 1;
        if height < 19 {
            return None;
        }
        let block = match face_color(center, top)? {
            Color::Blue => Block::B1,
            Color::Red => Block::B2,
            Color::Neutral => {
                // The blank grey hint is a 3. Ignore shading at the rounded corners.
                let face = hint.view(start + 2, top + 2, width - 4, height - 4);
                let ink = face.pixels().filter(|(_, _, p)| digits::is_ink(*p)).count();
                if ink < 12 {
                    Block::B3
                } else {
                    digits::read(&face)?
                }
            }
            Color::Empty => return None,
        };
        cards.push(block);
    }
    // A bonus shows a consecutive set of up to three values.
    cards.sort_unstable();
    let hint = Hint::new(*cards.last()?);
    hint.candidates()
        .eq(cards.into_iter().rev())
        .then_some(hint)
}
/// Read one settled board and its visible hint. Never treat an unknown tile as empty.
pub fn recognize(image: &RgbaImage) -> Result<(Board, Hint), String> {
    let crops = crop(image)?;
    let hint = read_hint(&crops.hint).ok_or(
        "Cannot read the next card. Check that iPhone Mirroring shows a game in progress.",
    )?;
    let mut cells = [[None; Board::COLS]; Board::ROWS];
    for (row, line) in crops.cells.iter().enumerate() {
        for (col, cell) in line.iter().enumerate() {
            cells[row][col] = read_cell(cell)
                .map_err(|reason| format!("Cannot read cell ({row}, {col}): {reason}"))?;
        }
    }
    let board = Board::from(cells);
    if board.largest_block().is_none() {
        return Err("No tiles found. Check that the game is visible.".into());
    }
    Ok((board, hint))
}
