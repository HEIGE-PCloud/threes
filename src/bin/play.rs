//! Run with `cargo run --bin play -- [SEED]`.
use std::{
    env,
    io::{self, IsTerminal, Write},
    process::ExitCode,
};

use crossterm::{
    cursor::{Hide, MoveTo, Show},
    event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute, queue,
    style::{Color, ResetColor, Stylize, style},
    terminal::{self, Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen},
};
use threes::{Block, Board, BoardStatus, Direction, Game, Start};

const HELP: &str = "Usage: play [SEED]\n\nMove with WASD or the arrow keys. R restarts the same seed, N deals a new game, Q quits.";
const WIDTH: u16 = 41;
const MIN_HEIGHT: u16 = 14;

enum Action {
    Swipe(Direction),
    Restart,
    New,
    Quit,
}

fn action(key: KeyEvent) -> Option<Action> {
    use KeyCode::*;
    if key.kind == KeyEventKind::Release {
        return None;
    }
    match key.code {
        Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => Some(Action::Quit),
        Char('q' | 'Q') | Esc => Some(Action::Quit),
        Char('r' | 'R') => Some(Action::Restart),
        Char('n' | 'N') => Some(Action::New),
        Up | Char('w' | 'W') => Some(Action::Swipe(Direction::Up)),
        Down | Char('s' | 'S') => Some(Action::Swipe(Direction::Down)),
        Left | Char('a' | 'A') => Some(Action::Swipe(Direction::Left)),
        Right | Char('d' | 'D') => Some(Action::Swipe(Direction::Right)),
        _ => None,
    }
}

struct Terminal;

impl Drop for Terminal {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), ResetColor, Show, LeaveAlternateScreen);
        let _ = terminal::disable_raw_mode();
    }
}

fn tile_color(block: Option<Block>) -> Color {
    use Block::*;
    Color::AnsiValue(match block {
        None => 236,
        Some(B1) => 117,
        Some(B2) => 210,
        Some(B3) => 255,
        Some(B6 | B12) => 159,
        Some(B24 | B48) => 120,
        Some(B96 | B192) => 222,
        Some(B384 | B768) => 215,
        Some(_) => 183,
    })
}

fn draw_board(
    out: &mut impl Write,
    board: Board,
    x: u16,
    y: u16,
    tile_height: u16,
) -> io::Result<()> {
    let mut cells = board.iter();
    for row in 0..4 {
        let top = y + row * (tile_height + 1);
        queue!(out, MoveTo(x, top))?;
        let border = if row == 0 {
            "┌─────────┬─────────┬─────────┬─────────┐"
        } else {
            "├─────────┼─────────┼─────────┼─────────┤"
        };
        write!(out, "{border}")?;
        let line: [_; 4] = std::array::from_fn(|_| *cells.next().unwrap());
        for dy in 0..tile_height {
            queue!(out, MoveTo(x, top + 1 + dy))?;
            for cell in line {
                write!(out, "│")?;
                let color = tile_color(cell);
                match cell {
                    _ if dy != tile_height / 2 => write!(out, "{}", "         ".on(color))?,
                    Some(block) => write!(
                        out,
                        "{}",
                        style(format_args!("{:^9}", block.value()))
                            .with(Color::AnsiValue(232))
                            .on(color)
                            .bold()
                    )?,
                    None => write!(out, "{}", "    ·    ".with(Color::AnsiValue(245)).on(color))?,
                }
            }
            write!(out, "│")?;
        }
    }
    queue!(out, MoveTo(x, y + 4 * (tile_height + 1)))?;
    write!(out, "└─────────┴─────────┴─────────┴─────────┘")
}

fn draw(
    out: &mut impl Write,
    game: &Game,
    seed: u64,
    status: BoardStatus,
    blocked: bool,
    (cols, rows): (u16, u16),
) -> io::Result<()> {
    queue!(out, MoveTo(0, 0), Clear(ClearType::All))?;
    if cols < WIDTH || rows < MIN_HEIGHT {
        write!(out, "Resize to at least {WIDTH} x {MIN_HEIGHT}. Q quits.")?;
        return out.flush();
    }

    let tile_height = if rows >= 22 { 3 } else { 1 };
    let base = 4 * (tile_height + 1) + 6;
    let gap = u16::from(rows >= base + 2);
    let height = base + gap * 2;
    let x = (cols - WIDTH) / 2;
    let y = (rows - height) / 2;
    let board = game.board();

    queue!(out, MoveTo(x, y))?;
    let label = if status.is_terminal() {
        "RESULT"
    } else {
        "NEXT"
    };
    write!(
        out,
        "{}",
        style(format_args!("SCORE         MOVES          {label}")).bold()
    )?;
    queue!(out, MoveTo(x, y + 1))?;
    write!(out, "{:<14}{:<15}", board.score(), game.moves())?;
    match status {
        BoardStatus::InProgress => {
            // Candidates are generated from the highest block down.
            let hint = game.hint();
            let mut values = [0; 3];
            for (slot, block) in values.iter_mut().rev().zip(hint.candidates()) {
                *slot = block.value();
            }
            for value in values.into_iter().filter(|&v| v != 0) {
                write!(out, "{} ", style(value).bold())?;
            }
        }
        BoardStatus::Won => write!(out, "{}", "You won!".bold())?,
        BoardStatus::Lost => write!(out, "{}", "Game over".bold())?,
    }

    draw_board(out, board, x, y + 2 + gap, tile_height)?;
    queue!(out, MoveTo(x, y + height - 3))?;
    write!(out, "Seed {seed}")?;
    if blocked {
        queue!(out, MoveTo(x + 29, y + height - 3))?;
        write!(out, "{}", "Blocked".yellow())?;
    }
    queue!(out, MoveTo(x, y + height - 1))?;
    write!(out, "WASD / arrows   R retry   N new   Q quit")?;
    out.flush()
}

fn play(mut seed: u64) -> io::Result<()> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(io::Error::other("play requires an interactive terminal"));
    }
    terminal::enable_raw_mode()?;
    let terminal = Terminal;
    let mut out = io::BufWriter::new(io::stdout());
    execute!(out, EnterAlternateScreen, Hide)?;

    let mut game = Game::new(seed, Start::Normal);
    let mut status = game.board().board_status();
    let mut blocked = false;
    loop {
        let size = terminal::size()?;
        draw(&mut out, &game, seed, status, blocked, size)?;
        let key = match event::read()? {
            Event::Key(key) => key,
            _ => continue,
        };
        match action(key) {
            Some(Action::Quit) => break,
            Some(command @ (Action::Restart | Action::New)) => {
                if matches!(command, Action::New) {
                    seed = rand::random();
                }
                game = Game::new(seed, Start::Normal);
                status = game.board().board_status();
                blocked = false;
            }
            Some(Action::Swipe(direction))
                if status.is_in_progress() && size.0 >= WIDTH && size.1 >= MIN_HEIGHT =>
            {
                let (next, moved) = game.step(direction);
                status = next;
                blocked = !moved;
            }
            _ => continue,
        }
    }
    drop(out);
    drop(terminal);
    println!(
        "Seed {seed}   Score {}   Moves {}",
        game.board().score(),
        game.moves()
    );
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let seed = match args.next().as_deref() {
        Some("-h" | "--help") => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Some(arg) => match arg.parse::<u64>() {
            Ok(seed) if args.next().is_none() => seed,
            _ => {
                eprintln!("Expected one unsigned 64-bit seed.\n{HELP}");
                return ExitCode::from(2);
            }
        },
        None => rand::random(),
    };
    match play(seed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("play: {err}");
            ExitCode::FAILURE
        }
    }
}
