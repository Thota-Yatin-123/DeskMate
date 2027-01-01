//! Runtime configuration, read once from the environment.

use std::{path::PathBuf, time::Duration};

pub const DEFAULT_MODEL: &str = "qwen3:1.7b";
const KWS_MODEL: &str = "kws/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20";
const VAD_MODEL: &str = "vad/silero_vad.onnx";
const WHISPER_MODEL: &str = "whisper/ggml-base.en-q5_1.bin";
const TTS_MODEL: &str = "tts/vits-piper-en_US-lessac-medium";

#[derive(Clone, Debug)]
pub struct Config {
    pub kws_dir: PathBuf,
    pub vad_model: PathBuf,
    pub whisper_model: PathBuf,
    pub tts_dir: PathBuf,
    pub llm_model: String,
    /// Silence that ends the user's turn.
    pub end_silence: Duration,
    /// Whether saying the wake phrase interrupts a reply.
    pub barge_in: bool,
}

impl Config {
    pub fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let get = |name: &str| lookup(name).filter(|value| !value.trim().is_empty());

        let assets = get("DESKMATE_ASSETS_DIR").map_or_else(
            || PathBuf::from(get("HOME").unwrap_or_default()).join("Developer/DeskMate-Assets"),
            PathBuf::from,
        );
        let path = |name: &str, relative: &str| {
            get(name).map_or_else(|| assets.join(relative), PathBuf::from)
        };

        Self {
            kws_dir: path("DESKMATE_KWS_MODEL_DIR", KWS_MODEL),
            vad_model: path("DESKMATE_VAD_MODEL", VAD_MODEL),
            whisper_model: path("DESKMATE_WHISPER_MODEL", WHISPER_MODEL),
            tts_dir: path("DESKMATE_TTS_MODEL", TTS_MODEL),
            llm_model: get("DESKMATE_MODEL").unwrap_or_else(|| DEFAULT_MODEL.to_owned()),
            end_silence: Duration::from_millis(
                get("DESKMATE_END_SILENCE_MS")
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(1200)
                    .clamp(500, 5000),
            ),
            barge_in: get("DESKMATE_BARGE_IN").is_none_or(|value| value != "0"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(pairs: &[(&str, &str)]) -> Config {
        Config::from_lookup(|name| {
            pairs.iter().find(|(key, _)| *key == name).map(|(_, value)| (*value).to_owned())
        })
    }

    #[test]
    fn keeps_the_original_default_asset_layout() {
        let config = config(&[("HOME", "/home/u")]);
        assert_eq!(
            config.vad_model,
            PathBuf::from("/home/u/Developer/DeskMate-Assets/vad/silero_vad.onnx")
        );
        assert_eq!(config.llm_model, "qwen3:1.7b");
        assert!(config.barge_in);
    }

    #[test]
    fn specific_overrides_beat_the_asset_root() {
        let config = config(&[
            ("DESKMATE_ASSETS_DIR", "/a"),
            ("DESKMATE_TTS_MODEL", "/voice"),
            ("DESKMATE_END_SILENCE_MS", "1"),
            ("DESKMATE_BARGE_IN", "0"),
        ]);
        assert_eq!(config.tts_dir, PathBuf::from("/voice"));
        assert!(config.whisper_model.starts_with("/a"));
        assert_eq!(config.end_silence, Duration::from_millis(500));
        assert!(!config.barge_in);
    }
}
