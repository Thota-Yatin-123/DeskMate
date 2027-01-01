//! Offline speech synthesis using Piper VITS through Sherpa-ONNX.

use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use piper_phonemize::phonemize;
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsModelConfig,
    OfflineTtsVitsModelConfig,
};

/// Generated mono floating-point audio.
pub struct SpeechAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Local Piper-based speech synthesizer.
pub struct SpeechSynthesizer {
    engine: OfflineTts,
}

impl SpeechSynthesizer {
    /// Load a Sherpa-compatible Piper VITS model directory.
    pub fn new(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let model_path = model_dir.join("en_US-lessac-medium.onnx");
        let tokens_path = model_dir.join("tokens.txt");

        ensure!(model_path.is_file(), "TTS model not found: {}", model_path.display());
        ensure!(tokens_path.is_file(), "TTS tokens not found: {}", tokens_path.display());

        let model = OfflineTtsModelConfig {
            vits: OfflineTtsVitsModelConfig {
                model: Some(model_path.to_string_lossy().into_owned()),
                tokens: Some(tokens_path.to_string_lossy().into_owned()),
                ..Default::default()
            },
            num_threads: 2,
            provider: Some("cpu".to_owned()),
            ..Default::default()
        };

        let config = OfflineTtsConfig { model, max_num_sentences: 1, ..Default::default() };

        let engine = OfflineTts::create(&config)
            .ok_or_else(|| anyhow!("Sherpa-ONNX could not load the Piper VITS model"))?;

        tracing::debug!(
            target: "dm::tts",
            sample_rate = engine.sample_rate(),
            speakers = engine.num_speakers(),
            "Piper TTS model loaded"
        );

        Ok(Self { engine })
    }

    /// Synthesize text into mono floating-point audio.
    pub fn synthesize(&self, text: &str) -> Result<SpeechAudio> {
        let text = text.trim();
        ensure!(!text.is_empty(), "Cannot synthesize empty text");

        let phonemes =
            phonemize(text, "en-us").ok_or_else(|| anyhow!("Piper phonemization failed"))?;

        let mut sentences = Vec::with_capacity(phonemes.num_sentences());

        for index in 0..phonemes.num_sentences() {
            let mut codepoints = phonemes
                .get_phonemes(index)
                .ok_or_else(|| anyhow!("Could not read phoneme sentence {index}"))?;

            if codepoints.is_empty() {
                continue;
            }

            // Piper VITS uses explicit sentence boundary tokens.
            codepoints.insert(0, '^' as i32);
            codepoints.push('$' as i32);
            sentences.push(codepoints);
        }

        ensure!(!sentences.is_empty(), "No phonemes produced for input text");

        let generation = GenerationConfig {
            speed: 1.0,
            phoneme_codepoints: Some(sentences),
            ..Default::default()
        };

        let generated = self
            .engine
            .generate_with_config(text, &generation, None::<fn(&[f32], f32) -> bool>)
            .ok_or_else(|| anyhow!("Sherpa-ONNX speech generation failed"))?;

        let samples = generated.samples().to_vec();
        ensure!(!samples.is_empty(), "TTS generated empty audio");

        let sample_rate = generated.sample_rate();
        ensure!(sample_rate > 0, "TTS returned invalid sample rate");

        Ok(SpeechAudio { samples, sample_rate: sample_rate as u32 })
    }

    /// Generate speech and save it as a WAV file.
    pub fn synthesize_to_file(
        &self,
        text: &str,
        output_path: impl AsRef<Path>,
    ) -> Result<SpeechAudio> {
        let audio = self.synthesize(text)?;
        let path = output_path.as_ref();

        ensure!(
            audio.sample_rate > 0 && audio.sample_rate <= u32::MAX / 2,
            "Invalid sample rate for a PCM WAV file"
        );

        ensure!(
            audio.samples.len() <= ((u32::MAX - 36) / 2) as usize,
            "Generated audio is too large for a standard WAV file"
        );

        ensure!(
            audio.samples.iter().all(|sample| sample.is_finite()),
            "Generated audio contains non-finite samples"
        );

        // Write a standard PCM WAV file without another audio dependency.
        let mut wav = Vec::with_capacity(44 + audio.samples.len() * 2);
        let data_size = (audio.samples.len() * 2) as u32;
        let byte_rate = audio.sample_rate * 2;

        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_size).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&audio.sample_rate.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_size.to_le_bytes());

        for sample in &audio.samples {
            let pcm = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
            wav.extend_from_slice(&pcm.to_le_bytes());
        }

        std::fs::write(path, wav)
            .with_context(|| format!("Could not write WAV file: {}", path.display()))?;

        Ok(audio)
    }
}

impl crate::pipeline::Synthesize for SpeechSynthesizer {
    fn synthesize(&self, text: &str) -> Result<SpeechAudio> {
        SpeechSynthesizer::synthesize(self, text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Requires the local Piper Lessac model"]
    fn synthesizes_speech_to_wav() {
        let model_dir = std::env::var("DESKMATE_TTS_MODEL").expect("Set DESKMATE_TTS_MODEL");

        let synthesizer = SpeechSynthesizer::new(model_dir).expect("Could not load TTS model");

        let audio = synthesizer
            .synthesize_to_file(
                "Hello! I am Dots, your personal assistant.",
                "/tmp/dots-tts-test.wav",
            )
            .expect("Speech synthesis failed");

        assert!(!audio.samples.is_empty());
        assert_eq!(audio.sample_rate, 22_050);

        println!(
            "Generated {:.2}s of audio at {} Hz",
            audio.samples.len() as f64 / audio.sample_rate as f64,
            audio.sample_rate
        );
    }
}
