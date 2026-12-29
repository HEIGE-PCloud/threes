use screencapturekit::{
    prelude::*, screenshot_manager::SCScreenshotManager, shareable_content::SCShareableContentInfo,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    unsafe { screencapturekit::ffi::sc_initialize_core_graphics() };
    let content = SCShareableContent::get()?;

    let window = content
        .windows()
        .into_iter()
        .find(|window| {
            window.title().as_deref() == Some("iPhone Mirroring")
                && window
                    .owning_application()
                    .is_some_and(|app| app.bundle_identifier() == "com.apple.ScreenContinuity")
        })
        .ok_or("iPhone Mirroring window not found")?;
    let filter = SCContentFilter::create().with_window(&window).build()?;
    let (width, height) = SCShareableContentInfo::for_filter(&filter)
        .ok_or("Could not read window dimensions")?
        .pixel_size();
    let config = SCStreamConfiguration::new()
        .with_width(width)
        .with_height(height)
        .with_shows_cursor(false)
        .with_ignores_shadows_single_window(true)?;

    let image = SCScreenshotManager::capture_image(&filter, &config)?;
    image.save_png("target/iphone.png")?;
    Ok(())
}
