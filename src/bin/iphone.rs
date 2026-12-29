use clap::Parser;

/// Use the arrow keys to play through iPhone Mirroring. Q or Esc quits.
///
/// Wait for the next board before moving again. Extra keys are ignored.
///
/// Redirect output to read one board and hint as plain text.
#[derive(Parser)]
struct Iphone {}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    Iphone::parse();

    #[cfg(target_os = "macos")]
    {
        threes::terminal::watch(
            || {
                let frame = threes::capture::iphone_window()?;
                Ok(threes::vision::recognize(&frame)?)
            },
            threes::input::send_arrow,
        )
    }

    #[cfg(not(target_os = "macos"))]
    Err("iPhone Mirroring requires macOS".into())
}
