//! Messages sent to the panel. Names and fields are the frontend contract.

use serde_json::json;
use tauri::{AppHandle, Emitter};

pub fn status(app: &AppHandle, status: &str, error: Option<&str>) {
    let _ = app.emit("speech-status", json!({ "status": status, "error": error }));
}

pub fn transcription(app: &AppHandle, text: &str, is_final: bool) {
    let _ = app.emit("transcription-update", json!({ "text": text, "is_final": is_final }));
}

pub fn token(app: &AppHandle, turn: u64, token: &str) {
    let _ = app.emit("assistant-token", json!({ "turn": turn, "token": token }));
}

pub fn complete(app: &AppHandle, turn: u64, text: &str, truncated: bool) {
    let _ = app
        .emit("assistant-complete", json!({ "turn": turn, "text": text, "truncated": truncated }));
}

pub fn assistant_error(app: &AppHandle, error: &str) {
    let _ = app.emit("assistant-error", json!({ "error": error }));
}

/// The sentence now being spoken.
pub fn caption(app: &AppHandle, turn: u64, text: &str, duration_ms: u64) {
    let _ = app.emit(
        "speech-caption",
        json!({ "turn": turn, "text": text, "duration_ms": duration_ms }),
    );
}

/// Microphone loudness from 0 to 1, sent only while recording.
pub fn audio_level(app: &AppHandle, level: f32) {
    let _ = app.emit("audio-level", json!({ "level": level }));
}
