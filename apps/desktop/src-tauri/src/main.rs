#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, State};

use deskmate_voice_engine::{AudioCapture, AudioResampler, LiveTranscriber};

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

#[derive(Default)]
struct SpeechState {
    running: Arc<AtomicBool>,
    worker: Mutex<Option<thread::JoinHandle<()>>>,
}

fn emit_status(app: &AppHandle, status: &str, error: Option<&str>) {
    let _ = app.emit(
        "speech-status",
        serde_json::json!({
            "status": status,
            "error": error
        }),
    );
}

fn emit_update(app: &AppHandle, text: &str, is_final: bool) {
    let _ = app.emit(
        "transcription-update",
        serde_json::json!({
            "text": text,
            "is_final": is_final
        }),
    );
}

#[tauri::command]
fn start_listening(app: AppHandle, state: State<'_, SpeechState>) -> Result<(), String> {
    let mut worker = state.worker.lock().map_err(|error| error.to_string())?;

    if state.running.load(Ordering::Acquire) {
        return Ok(());
    }

    if let Some(previous) = worker.take() {
        let _ = previous.join();
    }

    state.running.store(true, Ordering::Release);

    let running = Arc::clone(&state.running);

    *worker = Some(thread::spawn(move || {
        emit_status(&app, "loading", None);

        let result = run_speech_loop(&app, &running);

        running.store(false, Ordering::Release);

        match result {
            Ok(()) => emit_status(&app, "stopped", None),
            Err(error) => {
                tracing::error!("Speech recognition stopped: {error}");
                emit_status(&app, "error", Some(&error));
            }
        }
    }));

    Ok(())
}

#[tauri::command]
fn stop_listening(state: State<'_, SpeechState>) -> Result<(), String> {
    state.running.store(false, Ordering::Release);
    Ok(())
}

fn run_speech_loop(app: &AppHandle, running: &Arc<AtomicBool>) -> Result<(), String> {
    let home = PathBuf::from(
        std::env::var("HOME")
            .map_err(|error| format!("Could not determine home directory: {error}"))?,
    );

    let vad_path = std::env::var_os("DESKMATE_VAD_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("Developer/DeskMate-Assets/vad/silero_vad.onnx"));

    let whisper_path = std::env::var_os("DESKMATE_WHISPER_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("Developer/DeskMate-Assets/whisper/ggml-base.en-q5_1.bin"));

    if !vad_path.is_file() {
        return Err(format!("VAD model not found: {}", vad_path.display()));
    }

    if !whisper_path.is_file() {
        return Err(format!("Whisper model not found: {}", whisper_path.display()));
    }

    let mut transcriber = LiveTranscriber::new(&vad_path, &whisper_path)
        .map_err(|error| format!("Could not initialize speech models: {error:#}"))?;

    // A stop request during model loading must not open the microphone.
    if !running.load(Ordering::Acquire) {
        return Ok(());
    }

    let capture =
        AudioCapture::start().map_err(|error| format!("Could not start microphone: {error:#}"))?;

    // Also check after opening the device to handle a concurrent stop.
    if !running.load(Ordering::Acquire) {
        return Ok(());
    }

    let mut resampler = AudioResampler::new(capture.sample_rate())
        .map_err(|error| format!("Could not initialize resampler: {error:#}"))?;

    emit_status(app, "listening", None);

    while running.load(Ordering::Acquire) {
        if let Some(chunk) = capture.try_read_chunk() {
            let samples = resampler
                .push(&chunk)
                .map_err(|error| format!("Audio resampling failed: {error:#}"))?;

            let updates = transcriber
                .push_with_updates(&samples)
                .map_err(|error| format!("Transcription failed: {error:#}"))?;

            for update in updates {
                emit_update(app, &update.text, update.is_final);
            }
        } else {
            thread::sleep(Duration::from_millis(5));
        }
    }

    // Flush the resampler so the final captured samples are not discarded.
    let remaining = resampler
        .finish()
        .map_err(|error| format!("Could not flush audio resampler: {error:#}"))?;

    if !remaining.is_empty() {
        let updates = transcriber
            .push_with_updates(&remaining)
            .map_err(|error| format!("Final transcription update failed: {error:#}"))?;

        for update in updates {
            emit_update(app, &update.text, update.is_final);
        }
    }

    // Flush any speech segment still held by the VAD.
    let final_transcripts = transcriber
        .finish()
        .map_err(|error| format!("Could not finalize transcription: {error:#}"))?;

    for transcript in final_transcripts {
        emit_update(app, &transcript, true);
    }

    Ok(())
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
        .manage(SpeechState::default())
        .invoke_handler(tauri::generate_handler![start_listening, stop_listening])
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
