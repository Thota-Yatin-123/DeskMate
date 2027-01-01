//! Wake word, voice activity, speech recognition, synthesis and playback.

#![forbid(unsafe_code)]

mod capture;
pub mod pipeline;
pub mod playback;
mod resample;
pub mod speech_text;
pub mod stt;
pub mod tts;
pub mod turn;
mod vad;
mod wake;

pub use capture::AudioCapture;
pub use resample::AudioResampler;
pub use stt::{TranscriptionUpdate, WhisperRecognizer};
pub use vad::{SpeechRange, StreamingVad, VoiceActivity};
pub use wake::KeywordDetector;

/// Sample rate used by every speech model in this crate.
pub const SAMPLE_RATE: u32 = 16_000;
