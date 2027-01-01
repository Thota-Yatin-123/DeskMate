//! Connects the speech pipeline to the panel and the turn registry.

use std::{path::PathBuf, sync::Arc, time::Instant};

use anyhow::Result;
use deskmate_voice_engine::{
    pipeline::{AudioSink, SpeechEvent, SpeechPipeline},
    playback::Player,
    tts::SpeechSynthesizer,
};
use tauri::AppHandle;

use crate::{events, runtime::Shared};

pub fn start(app: AppHandle, shared: Arc<Shared>, model_dir: PathBuf) -> Result<SpeechPipeline> {
    let mut speaking_turn = 0;
    let speaking = std::sync::Mutex::new(move |turn: u64| {
        let first = speaking_turn != turn;
        speaking_turn = turn;
        first
    });

    SpeechPipeline::start(
        move || {
            let started = Instant::now();
            let loaded = SpeechSynthesizer::new(&model_dir);
            match &loaded {
                Ok(_) => tracing::info!(
                    target: "dm::model",
                    ms = started.elapsed().as_millis(),
                    "Piper voice ready"
                ),
                Err(error) => tracing::error!(
                    target: "dm::model",
                    "Piper voice failed to load: {error:#}"
                ),
            }
            loaded
        },
        Box::new(|| Ok(Box::new(Player::open()?) as Box<dyn AudioSink>)),
        move |event| match event {
            SpeechEvent::Speaking { turn, text, duration } => {
                if shared.turns.current_id() != Some(turn) {
                    return;
                }
                let first = speaking.lock().is_ok_and(|mut first| first(turn));
                if first {
                    tracing::info!(
                        target: "dm::tts",
                        after_request_ms = shared.since_request_ms(),
                        "Speaking"
                    );
                    events::status(&app, "speaking", None);
                }
                events::caption(&app, turn, &text, duration.as_millis() as u64);
                shared.set_caption(&text);
            }
            SpeechEvent::Synthesized { characters, took, audio, .. } => {
                tracing::debug!(
                    target: "dm::tts",
                    characters,
                    synth_ms = took.as_millis(),
                    audio_ms = audio.as_millis(),
                    "Chunk synthesised"
                );
            }
            SpeechEvent::Failed { error, .. } => {
                tracing::error!(target: "dm::tts", "Speech failed: {error}");
                events::assistant_error(&app, &format!("Couldn't play the reply aloud. {error}"));
            }
            SpeechEvent::Done { turn, cancelled } => {
                shared.set_caption("");
                if cancelled {
                    return;
                }
                tracing::info!(
                    target: "dm::tts",
                    total_ms = shared.since_request_ms(),
                    "Reply finished"
                );
                shared.turns.end(turn);
                // With the microphone off there is no follow-up window.
                if !shared.is_listening() {
                    events::status(&app, "stopped", None);
                }
            }
        },
    )
}
