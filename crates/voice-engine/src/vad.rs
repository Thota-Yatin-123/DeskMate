//! Silero voice-activity detection.

use std::time::Duration;

use anyhow::{Context, Result};

/// A completed stretch of speech, in samples since the last reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechRange {
    pub start: u64,
    pub end: u64,
}

/// The behaviour turn detection needs from a voice-activity detector.
pub trait VoiceActivity {
    /// Feeds 16 kHz mono audio and returns any runs that have just closed.
    fn push(&mut self, samples: &[f32]) -> Result<Vec<SpeechRange>>;
    /// Whether speech is currently in progress.
    fn is_active(&self) -> bool;
    /// Forgets all stream state; sample positions restart at zero.
    fn reset(&mut self);
}

/// Pause length that closes a VAD run.
///
/// The library default is 100 ms, which fragments ordinary speech between
/// words and clauses. This only marks a *pause*; the end of the user's turn
/// is decided separately by [`crate::turn::TurnRecorder`].
const MIN_GAP: Duration = Duration::from_millis(300);

/// Audio kept either side of detected speech so soft consonants survive.
const SPEECH_PAD: Duration = Duration::from_millis(120);

/// Streaming Silero voice-activity detector.
pub struct StreamingVad {
    session: silero::Session,
    stream: silero::StreamState,
    segmenter: silero::SpeechSegmenter,
}

impl StreamingVad {
    pub fn new(model_path: impl AsRef<std::path::Path>) -> Result<Self> {
        let session = silero::Session::from_file(model_path)
            .context("Could not load the Silero VAD ONNX model")?;

        let stream = silero::StreamState::new(silero::SampleRate::Rate16k);

        let options = silero::SpeechOptions::default()
            .with_min_gap_duration(MIN_GAP)
            .with_pad(SPEECH_PAD)
            .with_max_run_duration(Duration::from_secs(28));

        Ok(Self { session, stream, segmenter: silero::SpeechSegmenter::new(options) })
    }

    /// Flushes the model at the end of a recording and returns trailing runs.
    pub fn finish(&mut self) -> Result<Vec<SpeechRange>> {
        use silero::SpeechSegmenterExt;

        let mut ranges = Vec::new();

        if let Some(segment) = self
            .segmenter
            .finish_stream(&mut self.session, &mut self.stream)
            .context("Could not finish the Silero VAD stream")?
        {
            ranges.push(range(&segment));
        }

        self.drain_into(&mut ranges)?;
        Ok(ranges)
    }

    fn drain_into(&mut self, ranges: &mut Vec<SpeechRange>) -> Result<()> {
        use silero::SpeechSegmenterExt;

        while let Some(segment) = self
            .segmenter
            .push_samples(&mut self.session, &mut self.stream, &[])
            .context("Could not drain completed speech segments")?
        {
            ranges.push(range(&segment));
        }

        Ok(())
    }
}

fn range(segment: &silero::SpeechSegment) -> SpeechRange {
    SpeechRange { start: segment.start_sample(), end: segment.end_sample() }
}

impl VoiceActivity for StreamingVad {
    fn push(&mut self, samples: &[f32]) -> Result<Vec<SpeechRange>> {
        use silero::SpeechSegmenterExt;

        let mut ranges = Vec::new();

        if let Some(segment) = self
            .segmenter
            .push_samples(&mut self.session, &mut self.stream, samples)
            .context("Silero VAD inference failed")?
        {
            ranges.push(range(&segment));
        }

        self.drain_into(&mut ranges)?;
        Ok(ranges)
    }

    fn is_active(&self) -> bool {
        self.segmenter.is_active()
    }

    fn reset(&mut self) {
        self.stream.reset();
        self.segmenter.reset();
    }
}
