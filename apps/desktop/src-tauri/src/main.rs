#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, State};

use deskmate_ai_engine::{ChatMessage, ChatRequest, OllamaClient, OllamaConfig};
use deskmate_voice_engine::{
    AudioCapture, AudioResampler, KeywordDetector, LiveTranscriber, playback::AudioPlayback,
    tts::SpeechSynthesizer,
};
use tokio::sync::Mutex as AsyncMutex;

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

struct AiState {
    client: OllamaClient,
    history: Arc<AsyncMutex<Vec<ChatMessage>>>,
}

enum TtsCommand {
    Speak(String),
    Finish,
}

struct TtsState {
    sender: std::sync::mpsc::Sender<TtsCommand>,
    assistant_busy: Arc<AtomicBool>,
}

#[derive(Default)]
struct SpeechState {
    running: Arc<AtomicBool>,
    assistant_busy: Arc<AtomicBool>,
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

fn finish_assistant_turn(app: &AppHandle, assistant_busy: &AtomicBool) {
    let running = app.state::<SpeechState>().running.load(Ordering::Acquire);

    // Keep the panel visible. The wake loop will enter its 10-second
    // follow-up listening window as soon as playback is finished.
    emit_status(app, if running { "listening" } else { "stopped" }, None);

    assistant_busy.store(false, Ordering::Release);
}

/// Extract complete sentences from the streaming response buffer.
/// Long sentences are split at a nearby word boundary to avoid excessive delay.
fn take_speech_chunks(buffer: &mut String, flush: bool) -> Vec<String> {
    let mut chunks = Vec::new();

    loop {
        let mut boundary = None;
        let mut chars = buffer.char_indices().peekable();

        while let Some((index, character)) = chars.next() {
            let end = index + character.len_utf8();
            let next = chars.peek().map(|(_, next)| *next);

            if character == '\n'
                || (matches!(character, '.' | '!' | '?')
                    && next.map(|c| c.is_whitespace()).unwrap_or(flush))
            {
                boundary = Some(end);
                break;
            }
        }

        // Prevent an unusually long sentence from delaying speech indefinitely.
        if boundary.is_none() && buffer.chars().count() >= 240 {
            boundary = buffer
                .char_indices()
                .take_while(|(index, _)| *index <= 220)
                .filter(|(_, character)| character.is_whitespace())
                .map(|(index, character)| index + character.len_utf8())
                .last();
        }

        let Some(end) = boundary else {
            if flush && !buffer.trim().is_empty() {
                chunks.push(buffer.trim().to_owned());
                buffer.clear();
            }
            break;
        };

        let chunk = buffer[..end].trim().to_owned();
        buffer.drain(..end);

        if !chunk.is_empty() {
            chunks.push(chunk);
        }
    }

    chunks
}

/// Convert a Markdown-capable response into natural plain text for Piper.
/// The original response remains untouched for the UI and chat history.
fn clean_speech_text(input: &str) -> String {
    let mut text = input.to_owned();

    // Convert Markdown links to their visible labels.
    while let Some(open) = text.find('[') {
        let Some(link_start) = text[open..].find("](").map(|i| open + i) else {
            break;
        };
        let Some(close) = text[link_start + 2..].find(')').map(|i| link_start + 2 + i) else {
            break;
        };

        let label = text[open + 1..link_start].to_owned();
        text.replace_range(open..=close, &label);
    }

    let mut lines = Vec::new();

    for line in text.lines() {
        let mut line = line.trim();

        // Remove Markdown headings.
        while line.starts_with('#') {
            line = &line[1..];
        }
        line = line.trim_start();

        // Remove common list prefixes.
        for prefix in ["- ", "* ", "+ ", "> "] {
            if let Some(rest) = line.strip_prefix(prefix) {
                line = rest;
                break;
            }
        }

        // Remove numbered-list prefixes such as "1. " or "2) ".
        let digit_count = line.chars().take_while(|c| c.is_ascii_digit()).count();
        if digit_count > 0 {
            let rest = &line[digit_count..];
            if let Some(rest) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
                line = rest;
            }
        }

        lines.push(line);
    }

    text = lines.join(" ");

    // Remove inline formatting markers without removing their contents.
    for marker in ["**", "__", "~~", "`", "*", "_"] {
        text = text.replace(marker, "");
    }

    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn submit_transcript(app: &AppHandle, transcript: &str) {
    let transcript = transcript.trim().to_owned();

    if transcript.is_empty() {
        return;
    }

    let tts_state = app.state::<TtsState>();
    let assistant_busy = Arc::clone(&tts_state.assistant_busy);

    // Prevent multiple final transcription updates from starting parallel turns.
    if assistant_busy.swap(true, Ordering::AcqRel) {
        tracing::warn!("Ignoring duplicate transcript while assistant is busy");
        return;
    }

    let state = app.state::<AiState>();
    let client = state.client.clone();
    let history = Arc::clone(&state.history);
    let tts_sender = tts_state.sender.clone();
    let app = app.clone();

    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
    }

    emit_status(&app, "thinking", None);

    tauri::async_runtime::spawn(async move {
        let mut history = history.lock().await;

        if history.is_empty() {
            history.push(ChatMessage::system(
                "You are Dots, DeskMate's local voice assistant. \
                 Speak like a natural, helpful person having a conversation. \
                 Use clear, everyday English and complete sentences. \
                 Keep answers concise unless the user asks for detail. \
                 Output plain text suitable for being spoken aloud. \
                 Never use Markdown, bold, italics, asterisks, hashtags, backticks, \
                 tables, code fences, or decorative formatting. \
                 Avoid bullet lists; explain things naturally in sentences. \
                 Do not announce that you are an AI or describe your response format. \
                 Do not include stage directions or pronunciation instructions.",
            ));
        }

        history.push(ChatMessage::user(transcript));

        let request = ChatRequest::new("qwen3:1.7b", history.clone());
        let mut response = String::new();
        let mut speech_buffer = String::new();
        let mut queue_failed = false;

        // Ollama generation and Piper playback now run concurrently.
        let result = client
            .chat_stream(&request, |token| {
                response.push_str(token);
                speech_buffer.push_str(token);

                let _ = app.emit("assistant-token", serde_json::json!({ "token": token }));

                if !queue_failed {
                    for sentence in take_speech_chunks(&mut speech_buffer, false) {
                        let spoken = clean_speech_text(&sentence);
                        if !spoken.is_empty() && tts_sender.send(TtsCommand::Speak(spoken)).is_err()
                        {
                            queue_failed = true;
                            break;
                        }
                    }
                }
            })
            .await;

        match result {
            Ok(_) => {
                history.push(ChatMessage::assistant(response.clone()));

                let _ = app.emit("assistant-complete", serde_json::json!({ "text": response }));
            }
            Err(error) => {
                tracing::error!("AI generation failed: {error:#}");
                history.pop();

                let _ =
                    app.emit("assistant-error", serde_json::json!({ "error": error.to_string() }));
            }
        }

        // Speak any remaining text, including a final sentence without punctuation.
        if !queue_failed {
            for sentence in take_speech_chunks(&mut speech_buffer, true) {
                let spoken = clean_speech_text(&sentence);
                if !spoken.is_empty() && tts_sender.send(TtsCommand::Speak(spoken)).is_err() {
                    queue_failed = true;
                    break;
                }
            }
        }

        // Finish is queued AFTER every speech chunk. The worker only clears
        // assistant_busy after the final chunk has finished playing.
        if !queue_failed {
            if let Err(error) = tts_sender.send(TtsCommand::Finish) {
                tracing::error!("Could not finish the speech queue: {error}");
                finish_assistant_turn(&app, &assistant_busy);
            }
        } else {
            tracing::error!("Speech worker disconnected during generation");
            let _ = app.emit(
                "assistant-error",
                serde_json::json!({
                    "error": "The speech worker disconnected while generating the response."
                }),
            );
            finish_assistant_turn(&app, &assistant_busy);
        }
    });
}

#[tauri::command]
fn start_wake_listener(app: AppHandle, state: State<'_, SpeechState>) -> Result<(), String> {
    let mut worker = state.worker.lock().map_err(|error| error.to_string())?;

    if state.running.load(Ordering::Acquire) {
        return Ok(());
    }

    if let Some(previous) = worker.take() {
        let _ = previous.join();
    }

    state.running.store(true, Ordering::Release);

    let running = Arc::clone(&state.running);
    let assistant_busy = Arc::clone(&state.assistant_busy);

    *worker = Some(thread::spawn(move || {
        emit_status(&app, "loading", None);

        let result = run_wake_loop(&app, &running, &assistant_busy);

        running.store(false, Ordering::Release);

        match result {
            Ok(()) => emit_status(&app, "stopped", None),
            Err(error) => {
                tracing::error!("Wake listener stopped: {error}");
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.show();
                }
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

fn run_wake_loop(
    app: &AppHandle,
    running: &Arc<AtomicBool>,
    assistant_busy: &Arc<AtomicBool>,
) -> Result<(), String> {
    const SILENCE_TIMEOUT: Duration = Duration::from_secs(2);
    const SPEECH_START_TIMEOUT: Duration = Duration::from_secs(10);

    let home = PathBuf::from(
        std::env::var("HOME")
            .map_err(|error| format!("Could not determine home directory: {error}"))?,
    );

    let kws_path =
        std::env::var_os("DESKMATE_KWS_MODEL_DIR").map(PathBuf::from).unwrap_or_else(|| {
            home.join("Developer/DeskMate-Assets/kws/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20")
        });

    let vad_path = std::env::var_os("DESKMATE_VAD_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("Developer/DeskMate-Assets/vad/silero_vad.onnx"));

    let whisper_path = std::env::var_os("DESKMATE_WHISPER_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("Developer/DeskMate-Assets/whisper/ggml-base.en-q5_1.bin"));

    // Load all models before opening the microphone.
    // This avoids losing audio while Whisper initializes after wake detection.
    let mut detector = KeywordDetector::new(&kws_path)
        .map_err(|error| format!("Could not initialize wake-word detector: {error:#}"))?;

    let mut transcriber = LiveTranscriber::new(&vad_path, &whisper_path)
        .map_err(|error| format!("Could not initialize speech models: {error:#}"))?;

    if !running.load(Ordering::Acquire) {
        return Ok(());
    }

    // One microphone stream is shared by both listening modes.
    let capture =
        AudioCapture::start().map_err(|error| format!("Could not start microphone: {error:#}"))?;

    let mut resampler = AudioResampler::new(capture.sample_rate())
        .map_err(|error| format!("Could not initialize resampler: {error:#}"))?;

    if !running.load(Ordering::Acquire) {
        return Ok(());
    }

    let window = app
        .get_webview_window("main")
        .ok_or_else(|| "DeskMate main window was not found".to_owned())?;

    let _ = window.hide();

    let mut active = false;
    let mut awaiting_speech = false;
    let mut speech_start_deadline: Option<Instant> = None;
    let mut was_assistant_busy = false;
    let mut last_speech_at = Instant::now();

    emit_status(app, "wake_listening", None);
    tracing::info!("Wake-word listening started");

    while running.load(Ordering::Acquire) {
        let chunk = match capture.try_read_chunk() {
            Ok(Some(chunk)) => chunk,
            Ok(None) => {
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            Err(error) => {
                tracing::error!("Microphone capture failed: {error:#}");
                return Err(format!("Microphone capture failed: {error:#}"));
            }
        };

        let samples = resampler
            .push(&chunk)
            .map_err(|error| format!("Audio resampling failed: {error:#}"))?;

        if samples.is_empty() {
            continue;
        }

        if assistant_busy.load(Ordering::Acquire) {
            detector.reset();
            transcriber.reset();
            active = false;
            was_assistant_busy = true;
            continue;
        }

        // Discard the first chunk after playback. It may contain the tail
        // of the assistant's voice or audio captured during the transition.
        if was_assistant_busy {
            detector.reset();
            transcriber.reset();

            // Give the user 10 seconds to begin a follow-up utterance.
            active = true;
            awaiting_speech = true;
            speech_start_deadline = Some(Instant::now() + SPEECH_START_TIMEOUT);
            last_speech_at = Instant::now();
            was_assistant_busy = false;

            emit_status(app, "listening", None);
            continue;
        }

        if !active {
            if detector.push(&samples) {
                tracing::info!("Wake word detected");

                transcriber.reset();
                active = true;
                awaiting_speech = true;
                speech_start_deadline = Some(Instant::now() + SPEECH_START_TIMEOUT);
                last_speech_at = Instant::now();

                window
                    .show()
                    .map_err(|error| format!("Could not show DeskMate window: {error}"))?;

                emit_status(app, "listening", None);
            }

            continue;
        }

        let updates = transcriber
            .push_with_updates(&samples)
            .map_err(|error| format!("Transcription failed: {error:#}"))?;

        for update in updates {
            emit_update(app, &update.text, update.is_final);

            if update.is_final {
                submit_transcript(app, &update.text);
            }
        }

        if transcriber.is_speech_active() {
            if awaiting_speech {
                tracing::info!("Speech detected; switching to normal silence detection");
                awaiting_speech = false;
                speech_start_deadline = None;
            }
            last_speech_at = Instant::now();
        }

        let speech_start_expired = awaiting_speech
            && speech_start_deadline.map(|deadline| Instant::now() >= deadline).unwrap_or(false);

        let silence_expired = !awaiting_speech && last_speech_at.elapsed() >= SILENCE_TIMEOUT;

        if speech_start_expired || silence_expired {
            if speech_start_expired {
                tracing::info!("No speech started within the listening window");
            } else {
                tracing::info!("Speech silence timeout reached");
            }

            let final_transcripts = transcriber
                .finish()
                .map_err(|error| format!("Could not finalize transcription: {error:#}"))?;

            for transcript in final_transcripts {
                emit_update(app, &transcript, true);
                submit_transcript(app, &transcript);
            }

            transcriber.reset();
            active = false;
            awaiting_speech = false;
            speech_start_deadline = None;

            // If no transcript was submitted, the listening window expired.
            // Hide the panel and return to wake-word detection.
            if !assistant_busy.load(Ordering::Acquire) {
                tracing::info!("Follow-up window expired; returning to wake-word listening");

                let _ = window.hide();
                detector.reset();
                emit_status(app, "wake_listening", None);
            }

            if !running.load(Ordering::Acquire) {
                break;
            }
        }
    }

    // Flush buffered audio before finalizing a manually stopped session.
    let remaining = resampler
        .finish()
        .map_err(|error| format!("Could not flush audio resampler: {error:#}"))?;

    if active && !remaining.is_empty() {
        let updates = transcriber
            .push_with_updates(&remaining)
            .map_err(|error| format!("Final transcription update failed: {error:#}"))?;

        for update in updates {
            emit_update(app, &update.text, update.is_final);

            if update.is_final {
                submit_transcript(app, &update.text);
            }
        }
    }

    // Preserve any remaining transcript if the user manually stops listening.
    if active {
        for transcript in transcriber
            .finish()
            .map_err(|error| format!("Could not finalize transcription: {error:#}"))?
        {
            emit_update(app, &transcript, true);
            submit_transcript(app, &transcript);
        }
    }

    Ok(())
}

fn run_tts_worker(
    receiver: std::sync::mpsc::Receiver<TtsCommand>,
    app: AppHandle,
    assistant_busy: Arc<AtomicBool>,
) {
    let model_dir =
        std::env::var_os("DESKMATE_TTS_MODEL").map(PathBuf::from).unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                .join("Developer/DeskMate-Assets/tts/vits-piper-en_US-lessac-medium")
        });

    tracing::info!(
        model_directory = %model_dir.display(),
        "Loading local Piper speech model"
    );

    let synthesizer = match SpeechSynthesizer::new(&model_dir) {
        Ok(synthesizer) => {
            tracing::info!("Piper speech model ready");
            Some(synthesizer)
        }
        Err(error) => {
            tracing::error!("Could not initialize Piper: {error:#}");
            None
        }
    };

    let mut model_error_reported = false;

    while let Ok(command) = receiver.recv() {
        match command {
            TtsCommand::Speak(text) => {
                let Some(synthesizer) = synthesizer.as_ref() else {
                    if !model_error_reported {
                        let _ = app.emit(
                            "assistant-error",
                            serde_json::json!({
                                "error": "Piper could not load its local voice model. Check the terminal logs."
                            }),
                        );
                        model_error_reported = true;
                    }
                    continue;
                };

                tracing::info!(
                    characters = text.chars().count(),
                    "Synthesizing assistant speech chunk"
                );

                match synthesizer.synthesize(&text).and_then(|audio| AudioPlayback::play(&audio)) {
                    Ok(()) => {
                        tracing::info!("Speech chunk playback completed");
                    }
                    Err(error) => {
                        tracing::error!("Speech chunk failed: {error:#}");
                        let _ = app.emit(
                            "assistant-error",
                            serde_json::json!({
                                "error": format!("Speech playback failed: {error}")
                            }),
                        );
                    }
                }
            }

            TtsCommand::Finish => {
                tracing::info!("All generated speech chunks have finished playback");
                model_error_reported = false;
                finish_assistant_turn(&app, &assistant_busy);
            }
        }
    }

    tracing::warn!("TTS command channel closed");
}

fn main() {
    tracing_subscriber::fmt()
        .compact()
        .with_target(false)
        .with_thread_names(true)
        .with_ansi(true)
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(
            |_| {
                tracing_subscriber::EnvFilter::new("info,tao=warn,wry=warn,hyper=warn,reqwest=warn")
            },
        ))
        .init();

    let builder = tauri::Builder::default();

    let (tts_sender, tts_receiver) = std::sync::mpsc::channel::<TtsCommand>();
    let assistant_busy = Arc::new(AtomicBool::new(false));

    #[cfg(target_os = "macos")]
    let builder = builder.plugin(tauri_nspanel::init());

    let ai_client =
        OllamaClient::new(OllamaConfig::default()).expect("Could not initialize Ollama client");

    builder
        .manage(AiState { client: ai_client, history: Arc::new(AsyncMutex::new(Vec::new())) })
        .manage(TtsState { sender: tts_sender, assistant_busy: Arc::clone(&assistant_busy) })
        .manage(SpeechState {
            assistant_busy: Arc::clone(&assistant_busy),
            ..SpeechState::default()
        })
        .invoke_handler(tauri::generate_handler![start_wake_listener, stop_listening])
        .setup(move |app| {
            let tts_app = app.handle().clone();
            let tts_busy = Arc::clone(&assistant_busy);

            thread::Builder::new()
                .name("deskmate-tts".to_owned())
                .spawn(move || {
                    run_tts_worker(tts_receiver, tts_app, tts_busy);
                })
                .expect("Could not start TTS worker");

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
