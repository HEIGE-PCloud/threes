use clap::Parser;

/// Watch iPhone Mirroring once a second on macOS. Q or Esc quits.
///
/// Redirect output to read one board and hint as plain text.
#[derive(Parser)]
struct Iphone {}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    Iphone::parse();

    #[cfg(target_os = "macos")]
    {
        threes::terminal::watch(|| {
            let frame = threes::capture::iphone_window()?;
            Ok(threes::vision::recognize(&frame)?)
        })
    }

    #[cfg(not(target_os = "macos"))]
    Err("iPhone Mirroring requires macOS".into())
}
