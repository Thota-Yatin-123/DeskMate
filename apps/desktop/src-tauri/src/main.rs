#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod assistant;
mod config;
mod events;
mod listener;
mod logging;
mod runtime;
mod speech;
mod window;

use std::{
    sync::{Arc, Mutex, PoisonError, atomic::Ordering},
    thread,
    time::{Duration, Instant},
};

use deskmate_ai_engine::{OllamaClient, OllamaConfig, OllamaProvider};
use tauri::{AppHandle, Manager, RunEvent, State};

use crate::{assistant::Assistant, config::Config, listener::Control, runtime::Shared};

struct App {
    assistant: Assistant,
    config: Config,
    listener: Mutex<Option<listener::Handle>>,
}

impl App {
    fn listener(&self) -> std::sync::MutexGuard<'_, Option<listener::Handle>> {
        self.listener.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns false when there is no running listener to take the request.
    fn control(&self, control: Control) -> bool {
        self.listener().as_ref().is_some_and(|handle| {
            !handle.stop.load(Ordering::Acquire) && handle.control.send(control).is_ok()
        })
    }
}

#[tauri::command]
fn start_wake_listener(app: AppHandle, state: State<'_, App>) -> Result<(), String> {
    let mut current = state.listener();
    if current.as_ref().is_some_and(|handle| !handle.stop.load(Ordering::Acquire)) {
        return Ok(());
    }
    let handle =
        listener::spawn(app, state.assistant.clone(), state.config.clone(), current.take())
            .map_err(|error| format!("Could not start listening: {error:#}"))?;
    *current = Some(handle);
    Ok(())
}

#[tauri::command]
fn stop_listening(state: State<'_, App>) {
    if let Some(handle) = state.listener().as_ref() {
        handle.stop.store(true, Ordering::Release);
    }
}

/// Turns the microphone off and discards anything in progress. The panel stays
/// open so listening can be resumed.
#[tauri::command]
fn pause_listening(state: State<'_, App>) {
    state.control(Control::Pause);
    if let Some(handle) = state.listener().as_ref() {
        handle.stop.store(true, Ordering::Release);
    }
}

/// Stops the current reply and listens for what comes next.
#[tauri::command]
fn interrupt_reply(state: State<'_, App>) {
    if !state.control(Control::Interrupt) {
        state.assistant.shared.turns.cancel();
    }
}

/// Ends the conversation and hides the panel.
#[tauri::command]
fn dismiss_conversation(app: AppHandle, state: State<'_, App>) {
    if !state.control(Control::Dismiss) {
        state.assistant.shared.turns.cancel();
        window::hide(&app);
    }
}

/// The app has no dock or tray icon, so the panel needs its own way out.
#[tauri::command]
fn quit_app(app: AppHandle) {
    app.exit(0);
}

#[tauri::command]
fn set_panel_expanded(app: AppHandle, expanded: bool) -> Result<(), String> {
    window::set_expanded(&app, expanded).map_err(|error| error.to_string())
}

fn shut_down(state: &App) {
    tracing::info!(target: "dm::sys", "Shutting down");
    state.assistant.shared.turns.cancel();

    if let Some(handle) = state.listener().take() {
        // Discard anything in progress; quitting must not start a new reply.
        let _ = handle.control.send(Control::Pause);
        handle.stop.store(true, Ordering::Release);
        // Bounded wait: never hang on exit.
        let deadline = Instant::now() + Duration::from_secs(2);
        while !handle.thread.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
    }

    tracing::info!(
        target: "dm::sys",
        uptime_s = state.assistant.shared.uptime_seconds(),
        replies = state.assistant.shared.replies.load(Ordering::Relaxed),
        "Session closed"
    );
}

fn main() {
    logging::banner();
    logging::init();

    let config = Config::from_env();
    tracing::info!(
        target: "dm::sys",
        model = %config.llm_model,
        end_silence_ms = config.end_silence.as_millis(),
        barge_in = config.barge_in,
        "Booting"
    );

    let builder = tauri::Builder::default();

    #[cfg(target_os = "macos")]
    let builder = builder.plugin(tauri_nspanel::init());

    let client =
        OllamaClient::new(OllamaConfig::default()).expect("Could not initialize Ollama client");

    let app = builder
        .invoke_handler(tauri::generate_handler![
            start_wake_listener,
            stop_listening,
            pause_listening,
            interrupt_reply,
            dismiss_conversation,
            set_panel_expanded,
            quit_app
        ])
        .setup(move |app| {
            let shared = Arc::new(Shared::default());
            let speech =
                speech::start(app.handle().clone(), Arc::clone(&shared), config.tts_dir.clone())?;
            let provider = Arc::new(OllamaProvider::new(client.clone()));
            let assistant =
                Assistant { client, provider, model: config.llm_model.clone(), speech, shared };

            assistant.health_check(app.handle().clone());
            app.manage(App { assistant, config, listener: Mutex::new(None) });

            #[cfg(target_os = "macos")]
            {
                app.set_activation_policy(tauri::ActivationPolicy::Accessory);
                app.set_dock_visibility(false);
            }

            let main = app.get_webview_window("main").expect("Main window should exist");
            window::configure(&main)?;

            // There is no dock icon, so Ctrl+C is how a terminal session ends.
            let handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    handle.exit(0);
                }
            });

            tracing::info!(target: "dm::sys", "Interface online");
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Failed to run DeskMate");

    app.run(|handle, event| {
        if matches!(event, RunEvent::Exit)
            && let Some(state) = handle.try_state::<App>()
        {
            shut_down(&state);
        }
    });
}
