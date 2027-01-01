//! Turn detection: deciding where one spoken request starts and ends.
//!
//! All timing is measured in samples of the incoming audio rather than wall
//! clock time, so behaviour is deterministic and unaffected by scheduling.
//!
//! Memory stays bounded: before speech only a short pre-roll is retained, long
//! requests are handed off in completed pieces, and a turn has a hard cap.
//! Audio belonging to the current turn is never silently discarded.

use std::time::Duration;

use anyhow::Result;

use crate::{SAMPLE_RATE, VoiceActivity};

#[derive(Clone, Copy, Debug)]
pub struct TurnConfig {
    /// How long to wait for the user to start speaking.
    pub start_timeout: Duration,
    /// Silence after speech that ends the turn.
    pub end_silence: Duration,
    /// Hard cap on one turn.
    pub max_turn: Duration,
    /// Retained audio above this is committed at the next pause.
    pub commit_after: Duration,
    /// Minimum spacing between live transcription snapshots.
    pub partial_interval: Duration,
}

impl Default for TurnConfig {
    fn default() -> Self {
        Self {
            start_timeout: Duration::from_secs(10),
            end_silence: Duration::from_millis(1200),
            max_turn: Duration::from_secs(60),
            commit_after: Duration::from_secs(15),
            partial_interval: Duration::from_millis(1500),
        }
    }
}

/// Something the caller should act on.
#[derive(Debug, PartialEq)]
pub enum TurnEvent {
    /// The user has started speaking.
    SpeechStarted,
    /// A finished piece of a long turn. Transcribe it once and keep the text.
    Commit(Vec<f32>),
    /// Uncommitted audio so far, for live text. `id` lets a later
    /// [`TurnEvent::Finished`] reuse the result.
    Snapshot { id: u64, audio: Vec<f32> },
    /// The turn is over. No further events follow until [`TurnRecorder::reset`].
    Finished(TurnEnd),
}

#[derive(Debug, PartialEq)]
pub enum TurnEnd {
    /// Nobody spoke within the start window.
    NoSpeech,
    Heard {
        /// Audio not already sent in a [`TurnEvent::Commit`].
        audio: Vec<f32>,
        /// Set when that snapshot already covers all of the speech.
        reuse_snapshot: Option<u64>,
        /// The hard cap was reached while the user was still speaking.
        truncated: bool,
    },
}

/// Audio kept from before speech is detected.
const PRE_ROLL: u64 = SAMPLE_RATE as u64;
/// Continuous activity required before a turn counts as started, which keeps
/// clicks and bumps from being sent to the recogniser.
const CONFIRM_SPEECH: u64 = SAMPLE_RATE as u64 / 4;
/// Silence retained after the last word in the final audio.
const TAIL: u64 = SAMPLE_RATE as u64 * 3 / 10;

fn samples(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX / 16) * u64::from(SAMPLE_RATE) / 1000
}

pub struct TurnRecorder<V> {
    vad: V,
    config: TurnConfig,
    audio: Vec<f32>,
    /// Absolute position of `audio[0]`.
    audio_start: u64,
    total: u64,
    active_since: Option<u64>,
    started: bool,
    /// Where the most recent speech ended.
    speech_end: u64,
    /// Position covered by the most recent snapshot or commit.
    snapshot_mark: u64,
    /// Snapshot taken at a pause, with no speech since.
    pause_snapshot: Option<u64>,
    next_snapshot_id: u64,
    finished: bool,
}

impl<V: VoiceActivity> TurnRecorder<V> {
    pub fn new(vad: V, config: TurnConfig) -> Self {
        Self {
            vad,
            config,
            audio: Vec::new(),
            audio_start: 0,
            total: 0,
            active_since: None,
            started: false,
            speech_end: 0,
            snapshot_mark: 0,
            pause_snapshot: None,
            next_snapshot_id: 0,
            finished: false,
        }
    }

    /// Prepares for a new turn.
    pub fn reset(&mut self) {
        self.vad.reset();
        // Release capacity left over from a long turn.
        self.audio = Vec::new();
        self.audio_start = 0;
        self.total = 0;
        self.active_since = None;
        self.started = false;
        self.speech_end = 0;
        self.snapshot_mark = 0;
        self.pause_snapshot = None;
        self.finished = false;
    }

    pub fn has_speech(&self) -> bool {
        self.started && !self.finished
    }

    /// Number of samples currently buffered.
    pub fn buffered(&self) -> usize {
        self.audio.len()
    }

    pub fn push(&mut self, input: &[f32]) -> Result<Vec<TurnEvent>> {
        let mut events = Vec::new();

        if self.finished || input.is_empty() {
            return Ok(events);
        }

        self.audio.extend_from_slice(input);
        self.total += input.len() as u64;

        let closed = self.vad.push(input)?;
        let active = self.vad.is_active();

        if active {
            let since = *self.active_since.get_or_insert(self.total - input.len() as u64);
            if !self.started && self.total - since >= CONFIRM_SPEECH {
                self.start(&mut events);
            }
            self.speech_end = self.total;
            self.pause_snapshot = None;
        } else {
            self.active_since = None;
        }

        let paused = !active && !closed.is_empty();

        if let Some(last) = closed.last() {
            if !self.started {
                self.start(&mut events);
            }
            if !active {
                // Padding can reach slightly past the audio received so far.
                self.speech_end = last.end.min(self.total);
            }
        }

        if paused && self.total - self.audio_start >= samples(self.config.commit_after) {
            let cut = usize::try_from(self.total - self.audio_start).unwrap_or(usize::MAX);
            events.push(TurnEvent::Commit(self.audio.drain(..cut.min(self.audio.len())).collect()));
            self.audio_start = self.total;
            self.snapshot_mark = self.total;
            self.pause_snapshot = None;
        } else if paused && self.speech_end > self.snapshot_mark {
            let id = self.snapshot(&mut events);
            self.pause_snapshot = Some(id);
        } else if active
            && self.started
            && self.total - self.snapshot_mark >= samples(self.config.partial_interval)
        {
            self.snapshot(&mut events);
        }

        if !self.started {
            if self.active_since.is_none() {
                self.trim_pre_roll();
            }
            if self.total >= samples(self.config.start_timeout) && !active {
                self.finished = true;
                events.push(TurnEvent::Finished(TurnEnd::NoSpeech));
            }
        } else if !active
            && self.total.saturating_sub(self.speech_end) >= samples(self.config.end_silence)
        {
            events.push(TurnEvent::Finished(self.end(false)));
        } else if self.total >= samples(self.config.max_turn) {
            events.push(TurnEvent::Finished(self.end(active)));
        }

        Ok(events)
    }

    /// Ends the turn immediately, for example when listening is stopped.
    pub fn finish(&mut self) -> TurnEnd {
        if !self.finished && self.started {
            self.end(false)
        } else {
            self.finished = true;
            TurnEnd::NoSpeech
        }
    }

    fn start(&mut self, events: &mut Vec<TurnEvent>) {
        self.started = true;
        self.snapshot_mark = self.audio_start;
        events.push(TurnEvent::SpeechStarted);
    }

    fn snapshot(&mut self, events: &mut Vec<TurnEvent>) -> u64 {
        self.next_snapshot_id += 1;
        self.snapshot_mark = self.total;
        events.push(TurnEvent::Snapshot { id: self.next_snapshot_id, audio: self.audio.clone() });
        self.next_snapshot_id
    }

    fn trim_pre_roll(&mut self) {
        let keep = usize::try_from(PRE_ROLL).unwrap_or(usize::MAX);
        if self.audio.len() > keep {
            let excess = self.audio.len() - keep;
            self.audio.drain(..excess);
            self.audio_start += excess as u64;
        }
    }

    fn end(&mut self, truncated: bool) -> TurnEnd {
        self.finished = true;

        let keep_until = if truncated {
            self.total
        } else if self.speech_end <= self.audio_start {
            // Everything spoken was already committed. Sending the leftover
            // silence would invite Whisper to invent words.
            self.audio_start
        } else {
            (self.speech_end + TAIL).min(self.total)
        };
        let keep = usize::try_from(keep_until.saturating_sub(self.audio_start)).unwrap_or(0);
        let mut audio = std::mem::take(&mut self.audio);
        audio.truncate(keep);

        TurnEnd::Heard { audio, reuse_snapshot: self.pause_snapshot, truncated }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SpeechRange;

    /// Treats any loud chunk as speech and closes a run after 300 ms of quiet.
    #[derive(Default)]
    struct FakeVad {
        position: u64,
        start: Option<u64>,
        last_loud: u64,
    }

    impl VoiceActivity for FakeVad {
        fn push(&mut self, input: &[f32]) -> Result<Vec<SpeechRange>> {
            let begin = self.position;
            self.position += input.len() as u64;
            if input[0].abs() > 0.1 {
                self.start.get_or_insert(begin);
                self.last_loud = self.position;
            } else if let Some(start) = self.start {
                if self.position - self.last_loud >= 4_800 {
                    self.start = None;
                    return Ok(vec![SpeechRange { start, end: self.last_loud }]);
                }
            }
            Ok(Vec::new())
        }

        fn is_active(&self) -> bool {
            self.start.is_some()
        }

        fn reset(&mut self) {
            *self = Self::default();
        }
    }

    fn feed(turn: &mut TurnRecorder<FakeVad>, level: f32, ms: u64) -> Vec<TurnEvent> {
        let chunk = vec![level; 160];
        (0..ms / 10).flat_map(|_| turn.push(&chunk).unwrap()).collect()
    }

    fn recorder() -> TurnRecorder<FakeVad> {
        TurnRecorder::new(FakeVad::default(), TurnConfig::default())
    }

    fn ending(events: &[TurnEvent]) -> Option<&TurnEnd> {
        events.iter().find_map(|event| match event {
            TurnEvent::Finished(end) => Some(end),
            _ => None,
        })
    }

    #[test]
    fn a_mid_sentence_pause_does_not_end_the_turn() {
        let mut turn = recorder();
        let mut events = feed(&mut turn, 0.5, 1000);
        events.extend(feed(&mut turn, 0.0, 800));
        events.extend(feed(&mut turn, 0.5, 1000));
        assert!(ending(&events).is_none());

        events = feed(&mut turn, 0.0, 1500);
        let Some(TurnEnd::Heard { audio, truncated, .. }) = ending(&events) else {
            panic!("turn should have ended");
        };
        // Both halves and the pause between them are present.
        assert!(audio.len() >= 16 * 2800);
        assert!(!truncated);
    }

    #[test]
    fn gives_up_when_nobody_speaks() {
        let mut turn = recorder();
        assert!(ending(&feed(&mut turn, 0.0, 9_900)).is_none());
        assert_eq!(ending(&feed(&mut turn, 0.0, 200)), Some(&TurnEnd::NoSpeech));
    }

    #[test]
    fn a_short_click_is_not_speech() {
        let mut turn = recorder();
        let events = feed(&mut turn, 0.5, 100);
        assert!(!events.contains(&TurnEvent::SpeechStarted));
    }

    #[test]
    fn idle_audio_stays_bounded() {
        let mut turn = recorder();
        feed(&mut turn, 0.0, 9_000);
        assert!(turn.buffered() <= 16_000);
    }

    #[test]
    fn long_speech_keeps_every_sample_across_commits() {
        let mut turn = recorder();
        let mut events = Vec::new();
        for _ in 0..5 {
            events.extend(feed(&mut turn, 0.5, 6_000));
            events.extend(feed(&mut turn, 0.0, 500));
        }
        events.extend(feed(&mut turn, 0.0, 1_500));

        let committed: usize = events
            .iter()
            .filter_map(|event| match event {
                TurnEvent::Commit(audio) => Some(audio.len()),
                _ => None,
            })
            .sum();
        let Some(TurnEnd::Heard { audio, .. }) = ending(&events) else { panic!("no ending") };

        assert!(committed > 0);
        // 5 × 6 s of speech and 4 × 0.5 s of pauses, none of it lost.
        assert!(committed + audio.len() >= 16 * 32_000);
    }

    #[test]
    fn nothing_but_silence_remains_after_the_last_commit() {
        let mut turn = recorder();
        feed(&mut turn, 0.5, 16_000);
        let mut events = feed(&mut turn, 0.0, 400);
        assert!(events.iter().any(|event| matches!(event, TurnEvent::Commit(_))));
        events = feed(&mut turn, 0.0, 1_500);
        assert!(matches!(
            ending(&events),
            Some(TurnEnd::Heard { audio, .. }) if audio.is_empty()
        ));
    }

    #[test]
    fn endless_speech_is_capped_without_losing_the_start() {
        let mut turn = recorder();
        let events = feed(&mut turn, 0.5, 61_000);
        let Some(TurnEnd::Heard { audio, truncated, .. }) = ending(&events) else {
            panic!("no ending");
        };
        assert!(truncated);
        assert_eq!(audio.len(), 16 * 60_000);
    }

    #[test]
    fn a_pause_snapshot_is_reusable_only_if_nothing_followed() {
        let mut turn = recorder();
        feed(&mut turn, 0.5, 1_000);
        let events = feed(&mut turn, 0.0, 1_500);
        assert!(matches!(ending(&events), Some(TurnEnd::Heard { reuse_snapshot: Some(_), .. })));

        turn.reset();
        feed(&mut turn, 0.5, 1_000);
        feed(&mut turn, 0.0, 500);
        feed(&mut turn, 0.5, 400);
        assert!(matches!(turn.finish(), TurnEnd::Heard { reuse_snapshot: None, .. }));
    }

    #[test]
    fn produces_nothing_after_finishing_until_reset() {
        let mut turn = recorder();
        feed(&mut turn, 0.0, 10_100);
        assert!(feed(&mut turn, 0.5, 1_000).is_empty());
        turn.reset();
        assert!(feed(&mut turn, 0.5, 1_000).contains(&TurnEvent::SpeechStarted));
    }
}

#[cfg(test)]
mod model_tests {
    use super::*;
    use crate::{StreamingVad, tts::SpeechSynthesizer};

    #[test]
    #[ignore = "Requires the local Silero and Piper models"]
    fn a_spoken_request_with_pauses_stays_one_turn() {
        let vad = std::env::var("DESKMATE_VAD_MODEL").expect("Set DESKMATE_VAD_MODEL");
        let voice = std::env::var("DESKMATE_TTS_MODEL").expect("Set DESKMATE_TTS_MODEL");
        let voice = SpeechSynthesizer::new(voice).unwrap();

        let mut request = vec![0.0f32; 8_000];
        for phrase in ["Can you tell me", "how a rainbow forms"] {
            let audio = voice.synthesize(phrase).unwrap();
            // Nearest-sample conversion to 16 kHz is enough for detection.
            let step = f64::from(audio.sample_rate) / f64::from(SAMPLE_RATE);
            let length = (audio.samples.len() as f64 / step) as usize;
            request.extend((0..length).map(|i| audio.samples[(i as f64 * step) as usize]));
            request.extend([0.0; 8_000]);
        }
        let spoken = request.len();
        request.extend([0.0; 32_000]);

        let mut turn = TurnRecorder::new(StreamingVad::new(vad).unwrap(), TurnConfig::default());
        let endings: Vec<TurnEnd> = request
            .chunks(160)
            .flat_map(|chunk| turn.push(chunk).unwrap())
            .filter_map(|event| match event {
                TurnEvent::Finished(end) => Some(end),
                _ => None,
            })
            .collect();

        let [TurnEnd::Heard { audio, .. }] = endings.as_slice() else {
            panic!("expected exactly one turn, got {}", endings.len());
        };
        // Both phrases are in the audio sent to Whisper.
        assert!(audio.len() > spoken * 8 / 10, "{} of {spoken}", audio.len());
    }
}
