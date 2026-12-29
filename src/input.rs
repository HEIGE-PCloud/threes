//! Deliver arrow keys to iPhone Mirroring without changing the focused window.
use std::{ffi::c_void, ptr};

use crate::{Direction, capture::mirroring_window};

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPreflightPostEventAccess() -> bool;
    fn CGRequestPostEventAccess() -> bool;
    fn CGEventCreateKeyboardEvent(source: *const c_void, key: u16, down: bool) -> *mut c_void;
    fn CGEventSetFlags(event: *mut c_void, flags: u64);
    fn CGEventPostToPid(pid: i32, event: *const c_void);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(object: *const c_void);
}

// kVK_*Arrow in the macOS HIToolbox Events.h header.
fn key_code(direction: Direction) -> u16 {
    match direction {
        Direction::Left => 0x7b,
        Direction::Right => 0x7c,
        Direction::Down => 0x7d,
        Direction::Up => 0x7e,
    }
}

/// Post exactly one down/up pair. macOS does not acknowledge delivery, so
/// callers must observe the next frame to learn whether the board changed.
pub fn send_arrow(direction: Direction) -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: Both permission APIs take no arguments. Only request access
    // in response to an explicit key press, never when viewing a frame.
    if !unsafe { CGPreflightPostEventAccess() || CGRequestPostEventAccess() } {
        return Err("Allow Accessibility for the app running iphone in System Settings > Privacy & Security > Accessibility, then restart the command.".into());
    }

    // Re-resolve the exact window in case Mirroring has restarted.
    let (_, pid) = mirroring_window()?;
    let code = key_code(direction);
    // SAFETY: Null selects the default event source. Create both events
    // before posting either, and release each owned reference exactly once.
    unsafe {
        let down = CGEventCreateKeyboardEvent(ptr::null(), code, true);
        let up = CGEventCreateKeyboardEvent(ptr::null(), code, false);
        let ready = !down.is_null() && !up.is_null();
        for event in [down, up] {
            if ready {
                // Clear any modifier keys held on the physical keyboard.
                CGEventSetFlags(event, 0);
                CGEventPostToPid(pid, event);
            }
            if !event.is_null() {
                CFRelease(event);
            }
        }
        if !ready {
            return Err("Unable to create the macOS arrow key events".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_directions_to_macos_arrow_keys() {
        use Direction::*;
        assert_eq!([Up, Down, Left, Right].map(key_code), [126, 125, 123, 124]);
    }
}
