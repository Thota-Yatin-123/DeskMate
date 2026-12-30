#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tauri::{Manager, PhysicalPosition};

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

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let builder = tauri::Builder::default();

    #[cfg(target_os = "macos")]
    let builder = builder.plugin(tauri_nspanel::init());

    builder
        .setup(|app| {
            #[cfg(target_os = "macos")]
            {
                app.set_activation_policy(tauri::ActivationPolicy::Accessory);
                app.set_dock_visibility(false);
            }

            let window = app.get_webview_window("main").expect("Main window should exist");

            #[cfg(target_os = "macos")]
            macos_panel::configure(&window)?;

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
        })
        .run(tauri::generate_context!())
        .expect("Failed to run DeskMate");
}
