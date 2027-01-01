//! The floating panel: platform configuration, placement, size and visibility.

use tauri::{AppHandle, LogicalSize, Manager, PhysicalPosition, WebviewWindow};

/// Must match the window size in `tauri.conf.json`.
const WIDTH: f64 = 520.0;
const HEIGHT: f64 = 180.0;
const EXPANDED_HEIGHT: f64 = 400.0;

#[cfg(target_os = "macos")]
mod macos_panel {
    use tauri_nspanel::{CollectionBehavior, PanelLevel, StyleMask, WebviewWindowExt, tauri_panel};

    tauri_panel! {
        panel!(DeskMatePanel {
            config: {
                can_become_key_window: true,
                is_floating_panel: true
            }
        })
    }

    pub fn configure(window: &tauri::WebviewWindow) -> tauri::Result<()> {
        let panel = window
            .to_panel::<DeskMatePanel>()
            .expect("Failed to convert DeskMate window into NSPanel");

        panel.set_level(PanelLevel::Floating.value());

        panel
            .set_style_mask(StyleMask::empty().nonactivating_panel().into())
            .map_err(|error| std::io::Error::other(error.to_string()))?;

        panel.set_collection_behavior(
            CollectionBehavior::new()
                .stationary()
                .can_join_all_spaces()
                .full_screen_auxiliary()
                .into(),
        );

        panel.set_hides_on_deactivate(false);
        Ok(())
    }
}

/// Applies panel behaviour and pins the window to the top-right corner.
pub fn configure(window: &WebviewWindow) -> tauri::Result<()> {
    #[cfg(target_os = "macos")]
    macos_panel::configure(window)?;

    if let Some(monitor) = window.current_monitor()? {
        let position = monitor.position();
        let size = monitor.size();
        let window_size = window.outer_size()?;
        let margin = (16.0 * monitor.scale_factor()) as i32;

        let x = position.x + size.width as i32 - window_size.width as i32 - margin;
        let y = position.y + margin;

        window.set_position(PhysicalPosition::new(x, y))?;
    }

    Ok(())
}

pub fn show(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main")
        && let Err(error) = window.show()
    {
        tracing::warn!(target: "dm::sys", "Could not show the panel: {error}");
    }
}

pub fn hide(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main")
        && let Err(error) = window.hide()
    {
        tracing::warn!(target: "dm::sys", "Could not hide the panel: {error}");
    }
}

/// Grows the panel downwards to read long replies, or restores it.
pub fn set_expanded(app: &AppHandle, expanded: bool) -> tauri::Result<()> {
    if let Some(window) = app.get_webview_window("main") {
        let height = if expanded { EXPANDED_HEIGHT } else { HEIGHT };
        window.set_size(LogicalSize::new(WIDTH, height))?;
    }
    Ok(())
}
