//! "Hey Dots" keyword spotting with a local Sherpa Zipformer model.

use anyhow::{Result, anyhow};
use sherpa_onnx::{KeywordSpotter, KeywordSpotterConfig};

/// Streaming wake-word detector.
///
/// Input must be mono f32 PCM resampled to 16 kHz.
/// The detector owns its Sherpa model and a persistent keyword stream.
pub struct KeywordDetector {
    spotter: KeywordSpotter,
    stream: sherpa_onnx::OnlineStream,
}

impl KeywordDetector {
    /// Loads the local Sherpa Zipformer keyword model.
    pub fn new(model_dir: impl AsRef<std::path::Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref();

        let encoder = model_dir.join("encoder-epoch-13-avg-2-chunk-16-left-64.int8.onnx");
        let decoder = model_dir.join("decoder-epoch-13-avg-2-chunk-16-left-64.onnx");
        let joiner = model_dir.join("joiner-epoch-13-avg-2-chunk-16-left-64.int8.onnx");
        let tokens = model_dir.join("tokens.txt");
        let keywords = model_dir.join("keywords.txt");

        for path in [&encoder, &decoder, &joiner, &tokens, &keywords] {
            if !path.is_file() {
                return Err(anyhow!("Required wake-word asset not found: {}", path.display()));
            }
        }

        let mut config = KeywordSpotterConfig::default();

        config.model_config.transducer.encoder = Some(encoder.to_string_lossy().into_owned());
        config.model_config.transducer.decoder = Some(decoder.to_string_lossy().into_owned());
        config.model_config.transducer.joiner = Some(joiner.to_string_lossy().into_owned());
        config.model_config.tokens = Some(tokens.to_string_lossy().into_owned());
        config.model_config.num_threads = 1;
        config.model_config.provider = Some("cpu".into());
        config.model_config.debug = false;
        config.keywords_threshold = 0.25;
        config.keywords_score = 1.0;
        config.keywords_file = Some(keywords.to_string_lossy().into_owned());

        let spotter = KeywordSpotter::create(&config)
            .ok_or_else(|| anyhow!("Could not initialize Sherpa keyword spotter"))?;

        let stream = spotter.create_stream();

        tracing::debug!(target: "dm::wake", "Keyword spotter created");

        Ok(Self { spotter, stream })
    }

    /// Feeds a chunk of 16 kHz mono audio into the detector.
    ///
    /// Returns true when the configured `HEY_DOTS` keyword is detected.
    pub fn push(&mut self, samples: &[f32]) -> bool {
        if samples.is_empty() {
            return false;
        }

        self.stream.accept_waveform(16_000, samples);

        while self.spotter.is_ready(&self.stream) {
            self.spotter.decode(&self.stream);

            if let Some(result) = self.spotter.get_result(&self.stream)
                && result.keyword.trim_start_matches('@') == "HEY_DOTS"
            {
                self.spotter.reset(&self.stream);
                return true;
            }
        }

        false
    }

    /// Clears the streaming keyword state before listening resumes.
    pub fn reset(&mut self) {
        self.spotter.reset(&self.stream);
    }
}

#[cfg(test)]
mod keyword_detector_tests {
    use super::KeywordDetector;

    #[test]
    #[ignore = "requires the local Sherpa wake-word model assets"]
    fn loads_local_keyword_model() {
        let model_dir = std::env::var("DESKMATE_KWS_MODEL_DIR")
            .expect("Set DESKMATE_KWS_MODEL_DIR to the local KWS model directory");

        let detector =
            KeywordDetector::new(model_dir).expect("The local wake-word model should initialize");

        drop(detector);
    }

    #[test]
    #[ignore = "requires the local Sherpa model and /tmp/hey_dots.f32"]
    fn detects_hey_dots_from_audio() {
        let model_dir =
            std::env::var("DESKMATE_KWS_MODEL_DIR").expect("Set DESKMATE_KWS_MODEL_DIR");

        let audio_path =
            std::env::var("DESKMATE_KWS_AUDIO_F32").expect("Set DESKMATE_KWS_AUDIO_F32");

        let bytes = std::fs::read(audio_path).expect("Could not read test audio");

        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();

        assert!(!samples.is_empty(), "Test audio is empty");

        let mut detector =
            KeywordDetector::new(model_dir).expect("Could not initialize keyword detector");

        let mut detected = false;

        // Feed the recording through the actual production push() method.
        for chunk in samples.chunks(320) {
            if detector.push(chunk) {
                detected = true;
                break;
            }
        }

        // Simulate continued microphone input after the spoken phrase.
        // This is future audio, not offline stream finalization.
        let silence = vec![0.0_f32; 320];

        for _ in 0..50 {
            if detected {
                break;
            }

            detected = detector.push(&silence);
        }

        assert!(detected, "Rust push() did not recognize HEY_DOTS");
    }
}
