use screencapturekit::{
    prelude::*,
    screenshot_manager::{CGImageExt, SCScreenshotManager},
    shareable_content::SCShareableContentInfo,
};

/// Use the same window identity for screenshots and targeted key events.
pub(crate) fn mirroring_window() -> Result<(SCWindow, i32), Box<dyn std::error::Error>> {
    // SAFETY: The bridge queries CGMainDisplayID without arguments. This initializes
    // CoreGraphics before building a window filter in a command-line process.
    unsafe { screencapturekit::ffi::sc_initialize_core_graphics() };
    let content = SCShareableContent::get()?;

    content
        .windows()
        .into_iter()
        .find_map(|window| {
            let app = window.owning_application()?;
            let pid = app.process_id();
            (pid > 0
                && app.bundle_identifier() == "com.apple.ScreenContinuity"
                && window.title().as_deref() == Some("iPhone Mirroring"))
            .then_some((window, pid))
        })
        .ok_or_else(|| "iPhone Mirroring window not found".into())
}

/// Capture one iPhone Mirroring frame without writing it to disk.
/// Call from the main thread with screen recording access.
pub fn iphone_window() -> Result<image::RgbaImage, Box<dyn std::error::Error>> {
    let (window, _) = mirroring_window()?;
    let filter = SCContentFilter::create().with_window(&window).build()?;
    let (width, height) = SCShareableContentInfo::for_filter(&filter)
        .ok_or("Could not read window dimensions")?
        .pixel_size();
    let config = SCStreamConfiguration::new()
        .with_width(width)
        .with_height(height)
        .with_shows_cursor(false)
        .with_ignores_shadows_single_window(true)?;

    let frame = SCScreenshotManager::capture_image(&filter, &config)?;
    image::RgbaImage::from_raw(
        frame.width().try_into()?,
        frame.height().try_into()?,
        frame.rgba_data()?,
    )
    .ok_or_else(|| "Unexpected pixel data from ScreenCaptureKit".into())
}
