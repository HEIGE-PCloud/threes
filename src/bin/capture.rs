use screencapturekit::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let content = SCShareableContent::get()?;

    for window in content.windows() {
        if let Some(app) = window.owning_application() {
            println!("{} {:?}", app.bundle_identifier(), window.title());
        }
    }

    Ok(())
}
