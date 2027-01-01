//! Speech recognition with Whisper, plus the per-turn transcription session.

use anyhow::{Context, Result, anyhow};

use crate::SAMPLE_RATE;

/// Whisper processes 30 s windows; stay safely inside one.
const MAX_WINDOW: usize = SAMPLE_RATE as usize * 28;
/// whisper.cpp returns nothing for input shorter than one second.
const MIN_WINDOW: usize = SAMPLE_RATE as usize * 11 / 10;

/// A transcription update for live speech recognition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionUpdate {
    pub text: String,
    pub is_final: bool,
}

/// Turns 16 kHz mono audio into text.
pub trait Recognizer {
    fn transcribe(&mut self, samples: &[f32]) -> Result<String>;
}

pub struct WhisperRecognizer {
    // Field order matters: the state is released before its context.
    state: whisper_rs::WhisperState,
    _context: whisper_rs::WhisperContext,
}

impl WhisperRecognizer {
    pub fn new(model_path: impl AsRef<std::path::Path>) -> Result<Self> {
        use whisper_rs::{WhisperContext, WhisperContextParameters};

        // Without a logging backend this silences whisper.cpp's C++ output.
        whisper_rs::install_logging_hooks();

        let context =
            WhisperContext::new_with_params(model_path, WhisperContextParameters::default())
                .context("Could not load the Whisper model")?;

        let state = context.create_state().context("Could not create Whisper inference state")?;

        Ok(Self { state, _context: context })
    }

    fn transcribe_window(&mut self, samples: &[f32]) -> Result<String> {
        use whisper_rs::{FullParams, SamplingStrategy};

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

        params.set_language(Some("en"));
        params.set_n_threads(4);
        params.set_no_context(true);
        params.set_no_timestamps(true);
        params.set_suppress_blank(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        self.state.full(params, samples).context("Whisper transcription failed")?;

        let mut transcript = String::new();

        for segment in self.state.as_iter() {
            transcript.push_str(segment.to_str().context("Invalid UTF-8 in transcription")?);
        }

        Ok(clean_transcript(&transcript))
    }
}

impl Recognizer for WhisperRecognizer {
    fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        if samples.is_empty() {
            return Err(anyhow!("Cannot transcribe empty audio"));
        }

        let mut text = String::new();

        for window in samples.chunks(MAX_WINDOW) {
            let part = if window.len() < MIN_WINDOW {
                let mut padded = window.to_vec();
                padded.resize(MIN_WINDOW, 0.0);
                self.transcribe_window(&padded)?
            } else {
                self.transcribe_window(window)?
            };
            join(&mut text, &part);
        }

        Ok(text)
    }
}

/// Removes Whisper's non-speech annotations such as `[BLANK_AUDIO]` or
/// `(wind blowing)`, which would otherwise be sent to the model as a request.
pub fn clean_transcript(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut depth = 0usize;

    for character in raw.chars() {
        match character {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = depth.saturating_sub(1),
            '♪' => {}
            _ if depth == 0 => out.push(character),
            _ => {}
        }
    }

    let out = out.split_whitespace().collect::<Vec<_>>().join(" ");

    if out.chars().any(char::is_alphanumeric) { out } else { String::new() }
}

fn join(text: &mut String, part: &str) {
    if part.is_empty() {
        return;
    }
    if !text.is_empty() {
        text.push(' ');
    }
    text.push_str(part);
}

/// Accumulates the transcript of one turn across committed pieces and reuses a
/// pause snapshot so the final text is usually ready the moment the turn ends.
pub struct Transcription<R> {
    recognizer: R,
    committed: String,
    last_snapshot: Option<(u64, String)>,
}

impl<R: Recognizer> Transcription<R> {
    pub fn new(recognizer: R) -> Self {
        Self { recognizer, committed: String::new(), last_snapshot: None }
    }

    pub fn reset(&mut self) {
        self.committed.clear();
        self.last_snapshot = None;
    }

    pub fn commit(&mut self, audio: &[f32]) -> Result<()> {
        let text = self.recognizer.transcribe(audio)?;
        join(&mut self.committed, &text);
        self.last_snapshot = None;
        Ok(())
    }

    /// Returns the whole turn so far.
    pub fn snapshot(&mut self, id: u64, audio: &[f32]) -> Result<String> {
        let tail = self.recognizer.transcribe(audio)?;
        let mut full = self.committed.clone();
        join(&mut full, &tail);
        self.last_snapshot = Some((id, tail));
        Ok(full)
    }

    /// Returns the final text and resets for the next turn.
    pub fn finish(&mut self, audio: &[f32], reuse_snapshot: Option<u64>) -> Result<String> {
        let cached = match (&self.last_snapshot, reuse_snapshot) {
            (Some((id, text)), Some(wanted)) if *id == wanted => Some(text.clone()),
            _ => None,
        };

        let tail = match cached {
            Some(text) => Ok(text),
            None if audio.is_empty() => Ok(String::new()),
            None => self.recognizer.transcribe(audio),
        };

        let mut full = std::mem::take(&mut self.committed);
        self.reset();
        join(&mut full, &tail?);
        Ok(full)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reports the number of calls and the length of each request.
    struct Counting(usize);

    impl Recognizer for Counting {
        fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
            self.0 += 1;
            Ok(format!("part{}:{}", self.0, samples.len()))
        }
    }

    #[test]
    fn strips_non_speech_annotations() {
        assert_eq!(clean_transcript(" [BLANK_AUDIO]"), "");
        assert_eq!(clean_transcript("(wind blowing) Hello there. [Music]"), "Hello there.");
        assert_eq!(clean_transcript(" ... "), "");
    }

    #[test]
    fn committed_text_is_transcribed_once_and_kept() {
        let mut session = Transcription::new(Counting(0));
        session.commit(&[0.0; 10]).unwrap();
        assert_eq!(session.snapshot(1, &[0.0; 4]).unwrap(), "part1:10 part2:4");
        assert_eq!(session.finish(&[0.0; 6], None).unwrap(), "part1:10 part3:6");
    }

    #[test]
    fn reuses_a_matching_snapshot_without_transcribing_again() {
        let mut session = Transcription::new(Counting(0));
        session.snapshot(7, &[0.0; 4]).unwrap();
        assert_eq!(session.finish(&[0.0; 6], Some(7)).unwrap(), "part1:4");
        assert_eq!(session.recognizer.0, 1);

        session.snapshot(8, &[0.0; 4]).unwrap();
        assert_eq!(session.finish(&[0.0; 6], Some(99)).unwrap(), "part3:6");
    }
}
