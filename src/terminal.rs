//! Interactive terminal interface.
use std::{
    io::{self, IsTerminal, Write},
    time::{Duration, Instant},
};

use crate::{
    Block, Board, BoardStatus, Direction, Game, Hint, Start,
    agents::{Agent, SearchProgress},
};
use crossterm::{
    cursor::{Hide, MoveTo, Show},
    event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute, queue,
    style::{Color, ResetColor, Stylize, style},
    terminal::{self, Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen},
};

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

impl Terminal {
    fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let guard = Self;
        execute!(io::stdout(), EnterAlternateScreen, Hide)?;
        Ok(guard)
    }
}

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

fn draw_board<W: Write>(
    out: &mut W,
    board: Board,
    origin: Option<(u16, u16)>,
    tile_height: u16,
) -> io::Result<()> {
    // Interactive play positions each row. A snapshot scrolls normally.
    let line_start = |out: &mut W, line: u16| {
        if let Some((x, y)) = origin {
            queue!(out, MoveTo(x, y + line))?;
        } else if line > 0 {
            writeln!(out)?;
        }
        Ok::<_, io::Error>(())
    };
    let mut cells = board.iter();
    for row in 0..4 {
        let top = row * (tile_height + 1);
        line_start(out, top)?;
        let border = if row == 0 {
            "┌─────────┬─────────┬─────────┬─────────┐"
        } else {
            "├─────────┼─────────┼─────────┼─────────┤"
        };
        write!(out, "{border}")?;
        let line: [_; 4] = std::array::from_fn(|_| *cells.next().unwrap());
        for dy in 0..tile_height {
            line_start(out, top + 1 + dy)?;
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
    line_start(out, 4 * (tile_height + 1))?;
    write!(out, "└─────────┴─────────┴─────────┴─────────┘")
}

fn hint_values(hint: Hint) -> impl Iterator<Item = i32> {
    // Candidates are generated from the highest block down.
    let mut values = [0; 3];
    for (slot, block) in values.iter_mut().rev().zip(hint.candidates()) {
        *slot = block.value();
    }
    values.into_iter().filter(|&v| v != 0)
}

fn draw_hint(out: &mut impl Write, hint: Hint) -> io::Result<()> {
    for value in hint_values(hint) {
        write!(out, "{} ", style(value).bold())?;
    }
    Ok(())
}

/// Print a single observation without entering raw mode or moving the cursor.
pub fn print_snapshot(board: Board, hint: Hint) -> io::Result<()> {
    let mut out = io::stdout().lock();
    if out.is_terminal() {
        write!(out, "NEXT  ")?;
        draw_hint(&mut out, hint)?;
        writeln!(out)?;
        draw_board(&mut out, board, None, 1)?;
        writeln!(out)
    } else {
        write!(out, "NEXT ")?;
        for value in hint_values(hint) {
            write!(out, " {value}")?;
        }
        writeln!(out, "{board:?}")
    }
}

struct Layout {
    x: u16,
    y: u16,
    height: u16,
    gap: u16,
    tile_height: u16,
}

fn begin_frame(out: &mut impl Write, size: (u16, u16)) -> io::Result<Option<Layout>> {
    queue!(out, MoveTo(0, 0), Clear(ClearType::All))?;
    let layout = layout(size);
    if layout.is_none() {
        write!(out, "Resize to at least {WIDTH} x {MIN_HEIGHT}. Q quits.")?;
    }
    Ok(layout)
}

fn layout((cols, rows): (u16, u16)) -> Option<Layout> {
    if cols < WIDTH || rows < MIN_HEIGHT {
        return None;
    }

    let tile_height = if rows >= 22 { 3 } else { 1 };
    let base = 4 * (tile_height + 1) + 6;
    let gap = u16::from(rows >= base + 2);
    let height = base + gap * 2;
    let x = (cols - WIDTH) / 2;
    let y = (rows - height) / 2;
    Some(Layout {
        x,
        y,
        height,
        gap,
        tile_height,
    })
}

fn draw(
    out: &mut impl Write,
    game: &Game,
    seed: u64,
    status: BoardStatus,
    blocked: bool,
    size: (u16, u16),
) -> io::Result<()> {
    let Some(Layout {
        x,
        y,
        height,
        gap,
        tile_height,
    }) = begin_frame(out, size)?
    else {
        return out.flush();
    };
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
        BoardStatus::InProgress => draw_hint(out, game.hint())?,
        BoardStatus::Won => write!(out, "{}", "You won!".bold())?,
        BoardStatus::Lost => write!(out, "{}", "Game over".bold())?,
    }

    draw_board(out, board, Some((x, y + 2 + gap)), tile_height)?;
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

// Refresh only the status line while the search owns the main thread.
fn draw_search_depth(
    out: &mut impl Write,
    layout: &Layout,
    depth: usize,
    limit: usize,
    completed: Option<usize>,
) -> io::Result<()> {
    queue!(
        out,
        MoveTo(layout.x, layout.y + layout.height - 3),
        Clear(ClearType::UntilNewLine)
    )?;
    write!(out, "Expectimax  Depth {depth}/{limit}")?;
    if let Some(done) = completed {
        write!(out, "  Completed {done}")?;
    }
    out.flush()
}

#[derive(Default)]
struct LiveView {
    autoplay: bool,
    last: Option<(Board, Hint)>,
    frame: u64,
    pending: Option<Direction>,
    completed_depth: Option<usize>,
    error: Option<String>,
}

impl LiveView {
    /// A missed key or a stale screenshot must not trigger another swipe.
    /// The spawn location and the value of a bonus are the only unknowns.
    fn matches_move(&self, next: Board) -> bool {
        let (Some((board, hint)), Some(direction)) = (self.last, self.pending) else {
            return true;
        };
        let (swiped, positions) = board.swipe_with_positions(direction);
        positions.into_iter().flatten().any(|position| {
            hint.candidates()
                .any(|block| swiped.spawn(position, block) == next)
        })
    }

    fn plan(
        &mut self,
        agent: &mut impl Agent,
        out: &mut impl Write,
        size: (u16, u16),
    ) -> io::Result<Option<Direction>> {
        let Some((board, hint)) = self.last else {
            return Ok(None);
        };
        if !self.autoplay
            || self.pending.is_some()
            || self.error.is_some()
            || board.board_status().is_terminal()
        {
            return Ok(None);
        }
        let layout = layout(size);
        self.completed_depth = None;
        let mut result = Ok(());
        let direction = agent.act_with_progress(board, hint, &mut |event| match event {
            SearchProgress::Started { depth, limit } => {
                if let Some(layout) = &layout
                    && result.is_ok()
                {
                    result = draw_search_depth(out, layout, depth, limit, self.completed_depth);
                }
            }
            SearchProgress::Completed { depth } => self.completed_depth = Some(depth),
        });
        result?;
        Ok(Some(direction))
    }

    /// Lock immediately on a plain arrow press. A failed capture must not
    /// unlock input while the displayed board is stale.
    fn begin_move(&mut self, key: KeyEvent) -> Option<Direction> {
        if self.autoplay
            || self.pending.is_some()
            || self.last.is_none()
            || self.error.is_some()
            || key.kind != KeyEventKind::Press
            || !key.modifiers.is_empty()
        {
            return None;
        }
        let direction = match key.code {
            KeyCode::Up => Direction::Up,
            KeyCode::Down => Direction::Down,
            KeyCode::Left => Direction::Left,
            KeyCode::Right => Direction::Right,
            _ => return None,
        };
        self.pending = Some(direction);
        Some(direction)
    }

    fn update(&mut self, observation: Result<(Board, Hint), Box<dyn std::error::Error>>) {
        match observation {
            Ok((next, _)) if self.autoplay && !self.matches_move(next) => {
                self.error = Some("Waiting for expected board".into());
            }
            Ok(position) => {
                self.last = Some(position);
                self.frame += 1;
                self.pending = None;
                self.completed_depth = None;
                self.error = None;
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn draw(&self, out: &mut impl Write, size: (u16, u16)) -> io::Result<()> {
        let Some(Layout {
            x,
            y,
            height,
            gap,
            tile_height,
        }) = begin_frame(out, size)?
        else {
            return out.flush();
        };

        if let Some((board, hint)) = self.last {
            queue!(out, MoveTo(x, y))?;
            write!(out, "{}", "SCORE         FRAME          NEXT".bold())?;
            queue!(out, MoveTo(x, y + 1))?;
            write!(out, "{:<14}{:<15}", board.score(), self.frame)?;
            draw_hint(out, hint)?;
            draw_board(out, board, Some((x, y + 2 + gap)), tile_height)?;
        } else {
            queue!(out, MoveTo(x, y + height / 2))?;
            write!(out, "Waiting for iPhone Mirroring...")?;
        }

        queue!(out, MoveTo(x, y + height - 3))?;
        if let Some(error) = &self.error {
            let reason = error.lines().next().unwrap_or_default();
            let reason = reason.split(". ").next().unwrap_or_default();
            write!(out, "{}", format!("{reason:.41}").yellow())?;
        } else if let Some(direction) = self.pending {
            let player = if self.autoplay {
                "Expectimax"
            } else {
                "Manual"
            };
            write!(out, "{player}  {direction:?}")?;
            if self.autoplay
                && let Some(depth) = self.completed_depth
            {
                write!(out, "  Depth {depth}")?;
            }
        } else if self
            .last
            .is_some_and(|(board, _)| board.board_status().is_terminal())
        {
            write!(out, "Game over")?;
        } else if self.autoplay {
            write!(out, "Expectimax thinking...")?;
        }
        queue!(out, MoveTo(x, y + height - 1))?;
        let status = match (&self.last, &self.error, self.pending) {
            (None, _, _) => "Retrying in 1s",
            (_, Some(_), _) => "Last good frame - retrying in 1s",
            _ if self.autoplay => "Space manual",
            (_, _, Some(_)) => "Updating board - input locked",
            _ => "Arrows move   Space auto",
        };
        write!(out, "{status:<35}Q quit")?;
        out.flush()
    }
}

/// In automatic mode the agent acts once per confirmed observation. Manual
/// mode keeps the same input lock and lets the user choose the next move.
pub fn watch(
    mut observe: impl FnMut() -> Result<(Board, Hint), Box<dyn std::error::Error>>,
    mut send: impl FnMut(Direction) -> Result<(), Box<dyn std::error::Error>>,
    mut agent: impl Agent,
    autoplay: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if !io::stdout().is_terminal() || !io::stdin().is_terminal() {
        let (board, hint) = observe()?;
        print_snapshot(board, hint)?;
        return Ok(());
    }

    let _terminal = Terminal::enter()?;
    let mut out = io::BufWriter::new(io::stdout());
    let mut view = LiveView {
        autoplay,
        ..Default::default()
    };
    let idle_interval = Duration::from_secs(1);
    let animation_delay = Duration::from_millis(500);
    loop {
        let mut deadline = Instant::now() + idle_interval;
        view.update(observe());
        let size = terminal::size()?;
        view.draw(&mut out, size)?;
        let mut planned = view.plan(&mut agent, &mut out, size)?;

        // Handle quit or pause queued during capture and search before
        // sending a planned move. Discard queued arrows as in manual mode.
        let mut draining = true;
        loop {
            let timeout = if draining {
                Duration::ZERO
            } else {
                deadline.saturating_duration_since(Instant::now())
            };
            let direction = if event::poll(timeout)? {
                match event::read()? {
                    Event::Key(key) if matches!(action(key), Some(Action::Quit)) => return Ok(()),
                    Event::Key(key)
                        if key.code == KeyCode::Char(' ') && key.kind == KeyEventKind::Press =>
                    {
                        planned = None;
                        view.autoplay = !view.autoplay;
                        view.draw(&mut out, terminal::size()?)?;
                        None
                    }
                    Event::Resize(cols, rows) => {
                        view.draw(&mut out, (cols, rows))?;
                        None
                    }
                    Event::Key(key) if !draining => view.begin_move(key),
                    _ => None,
                }
            } else if draining {
                draining = false;
                planned.take()
            } else {
                break;
            };

            if let Some(direction) = direction {
                view.pending = Some(direction);
                view.draw(&mut out, terminal::size()?)?;
                send(direction)?;
                deadline = Instant::now() + animation_delay;
            }
            if !draining && Instant::now() >= deadline {
                break;
            }
        }
    }
}

/// Run the terminal interface until the player quits.
pub fn play(mut seed: u64) -> io::Result<()> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(io::Error::other("play requires an interactive terminal"));
    }
    let terminal = Terminal::enter()?;
    let mut out = io::BufWriter::new(io::stdout());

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

#[cfg(test)]
mod tests {
    use super::*;

    fn live_screen(view: &LiveView, size: (u16, u16)) -> String {
        let mut out = Vec::new();
        view.draw(&mut out, size).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn live_search_shows_each_started_depth_and_the_depth_of_the_chosen_move() {
        use crate::agents::{ExpectimaxAgent, ExpectimaxConfig};
        let game = Game::new(42, Start::Normal);
        for iterative_deepening in [false, true] {
            let mut agent = ExpectimaxAgent::new(
                0,
                &ExpectimaxConfig {
                    iterative_deepening,
                    parallel_depth: 2,
                    ..Default::default()
                },
            );
            let mut view = LiveView {
                autoplay: true,
                ..Default::default()
            };
            view.update(Ok((game.board(), game.hint())));
            let size = (WIDTH, MIN_HEIGHT);
            let mut output = io::BufWriter::new(Vec::new());
            let direction = view.plan(&mut agent, &mut output, size).unwrap().unwrap();
            // Inspect the underlying writer to verify progress is flushed.
            let progress = std::str::from_utf8(output.get_ref()).unwrap();
            assert_eq!(progress.contains("Depth 1/2"), iterative_deepening);
            assert!(progress.contains("Depth 2/2"));
            assert_eq!(progress.contains("Completed 1"), iterative_deepening);
            view.pending = Some(direction);
            assert!(live_screen(&view, size).contains(&format!("{direction:?}  Depth 2")));
        }
    }

    #[test]
    fn autoplay_waits_for_the_expected_spawn_and_handles_repeated_hints() {
        use crate::agents::{ExpectimaxAgent, ExpectimaxConfig};
        let mut agent = ExpectimaxAgent::new(0, &ExpectimaxConfig::default());
        let mut view = LiveView {
            autoplay: true,
            ..Default::default()
        };
        let mut game = Game::new(42, Start::Normal);
        assert_eq!(
            view.plan(&mut agent, &mut io::sink(), (80, 24)).unwrap(),
            None
        );
        for _ in 0..12 {
            let position = (game.board(), game.hint());
            view.update(Ok(position));
            assert!(view.error.is_none());
            assert_eq!(
                view.begin_move(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE)),
                None
            );
            let direction = view
                .plan(&mut agent, &mut io::sink(), (80, 24))
                .unwrap()
                .unwrap();
            view.pending = Some(direction);
            assert!(game.step(direction).1);

            // Retries must neither choose another move nor replace the last good frame.
            for frame in [
                Err("unreadable hint".into()),
                Ok(position),
                Ok((Board::default(), game.hint())),
            ] {
                view.update(frame);
                assert_eq!(
                    view.plan(&mut agent, &mut io::sink(), (80, 24)).unwrap(),
                    None
                );
                assert_eq!(view.last, Some(position));
                assert_eq!(view.pending, Some(direction));
            }
        }
        assert_eq!(view.frame, 12);
    }

    #[test]
    fn autoplay_checks_the_previous_hint_and_the_changed_edge() {
        let board = Board::default().spawn((1, 0), Block::B192);
        let mut view = LiveView {
            autoplay: true,
            last: Some((board, Hint::new(Block::B24))),
            pending: Some(Direction::Up),
            ..Default::default()
        };
        let swiped = board.swipe(Direction::Up);
        assert!(!view.matches_move(swiped.spawn((3, 1), Block::B12)));
        assert!(!view.matches_move(swiped.spawn((3, 0), Block::B3)));
        for bonus in [Block::B6, Block::B12, Block::B24] {
            assert!(view.matches_move(swiped.spawn((3, 0), bonus)));
        }
        let next = (swiped.spawn((3, 0), Block::B6), Hint::new(Block::B1));
        view.update(Ok(next));
        assert_eq!(view.last, Some(next));
        assert_eq!(view.pending, None);
    }

    #[test]
    fn manual_mode_and_terminal_boards_never_invoke_the_agent() {
        use crate::agents::{ExpectimaxAgent, ExpectimaxConfig};
        let mut agent = ExpectimaxAgent::new(0, &ExpectimaxConfig::default());
        let mut view = LiveView::default();
        let hint = Hint::new(Block::B3);
        view.update(Ok((Board::default().spawn((0, 0), Block::B3), hint)));
        assert_eq!(
            view.plan(&mut agent, &mut io::sink(), (80, 24)).unwrap(),
            None
        );
        view.autoplay = true;
        for board in [
            Board::default(),
            Board::default().spawn((0, 0), Block::B12288),
        ] {
            view.update(Ok((board, hint)));
            assert_eq!(
                view.plan(&mut agent, &mut io::sink(), (80, 24)).unwrap(),
                None
            );
        }
    }

    #[test]
    fn live_arrows_stay_locked_until_a_successful_read_even_for_a_blocked_swipe() {
        let mut view = LiveView::default();
        let up = KeyEvent::new(KeyCode::Up, KeyModifiers::NONE);
        let right = KeyEvent::new(KeyCode::Right, KeyModifiers::NONE);
        let position = (
            Board::default().spawn((0, 0), Block::B3),
            Hint::new(Block::B1),
        );

        assert_eq!(view.begin_move(up), None);
        view.update(Ok(position));
        assert_eq!(view.begin_move(up), Some(Direction::Up));
        assert!(live_screen(&view, (80, 24)).contains("input locked"));
        assert_eq!(view.begin_move(right), None);
        view.update(Err("unreadable frame".into()));
        assert_eq!(view.begin_move(right), None);

        // Up was blocked. An unchanged board is still a fresh observation.
        view.update(Ok(position));
        assert_eq!(view.begin_move(right), Some(Direction::Right));
    }

    #[test]
    fn live_input_accepts_only_plain_arrow_presses_on_a_fresh_board() {
        let mut view = LiveView::default();
        let position = (Board::default(), Hint::new(Block::B1));
        view.update(Ok(position));
        let mut key = KeyEvent::new(KeyCode::Left, KeyModifiers::NONE);
        for kind in [KeyEventKind::Repeat, KeyEventKind::Release] {
            key.kind = kind;
            assert_eq!(view.begin_move(key), None);
        }
        assert_eq!(
            view.begin_move(KeyEvent::new(KeyCode::Up, KeyModifiers::ALT)),
            None
        );
        assert_eq!(
            view.begin_move(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE)),
            None
        );
        view.update(Err("disconnected".into()));
        assert_eq!(
            view.begin_move(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE)),
            None
        );
        for (code, direction) in [
            (KeyCode::Left, Direction::Left),
            (KeyCode::Right, Direction::Right),
            (KeyCode::Up, Direction::Up),
            (KeyCode::Down, Direction::Down),
        ] {
            view.update(Ok(position));
            assert_eq!(
                view.begin_move(KeyEvent::new(code, KeyModifiers::NONE)),
                Some(direction)
            );
        }
    }

    #[test]
    fn live_view_retries_and_marks_stale_frames_until_recovery() {
        let mut view = LiveView::default();
        let size = (80, 24);
        view.update(Err("window missing".into()));
        let waiting = live_screen(&view, size);
        assert!(waiting.contains("window missing"));
        assert!(!waiting.contains("SCORE"));

        let board = Board::default().spawn((0, 0), Block::B192);
        view.update(Ok((board, Hint::new(Block::B2))));
        view.update(Err("unreadable hint".into()));
        let stale = live_screen(&view, size);
        assert!(stale.contains("192"));
        assert!(stale.contains("Last good frame"));
        assert!(stale.contains("unreadable hint"));
        assert_eq!(view.frame, 1);

        let next = Board::default().spawn((1, 1), Block::B384);
        view.update(Ok((next, Hint::new(Block::B1))));
        let current = live_screen(&view, size);
        assert!(current.contains("384"));
        assert!(!current.contains("Last good frame"));
        assert!(!current.contains("unreadable hint"));
        assert_eq!(view.frame, 2);
        assert_eq!(view.last, Some((next, Hint::new(Block::B1))));
    }

    #[test]
    fn live_view_redraws_the_same_observation_after_resize() {
        let mut view = LiveView::default();
        view.update(Ok((Board::default(), Hint::new(Block::B1))));
        assert!(live_screen(&view, (WIDTH - 1, MIN_HEIGHT)).contains("Resize"));
        assert!(live_screen(&view, (WIDTH, MIN_HEIGHT)).contains("NEXT"));
        assert_eq!(view.frame, 1);
    }

    #[test]
    fn snapshot_uses_normal_line_breaks_and_ascending_hints() {
        let mut out = Vec::new();
        draw_board(&mut out, Board::default(), None, 1).unwrap();
        let output = String::from_utf8(out).unwrap();
        assert_eq!(output.lines().count(), 9);
        assert!(!output.contains("\x1b[1;1H"));
        assert_eq!(
            hint_values(Hint::new(Block::B48)).collect::<Vec<_>>(),
            [12, 24, 48]
        );
    }

    #[test]
    fn arrows_and_wasd_map_to_swipes_but_releases_do_not() {
        for (code, letter, direction) in [
            (KeyCode::Up, 'w', Direction::Up),
            (KeyCode::Down, 's', Direction::Down),
            (KeyCode::Left, 'a', Direction::Left),
            (KeyCode::Right, 'd', Direction::Right),
        ] {
            for key in [code, KeyCode::Char(letter)] {
                let mut event = KeyEvent::new(key, KeyModifiers::NONE);
                assert!(matches!(action(event), Some(Action::Swipe(d)) if d == direction));
                event.kind = KeyEventKind::Release;
                assert!(action(event).is_none());
            }
        }
    }
}
