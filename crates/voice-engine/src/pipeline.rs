//! Speech pipeline: synthesis and playback on separate threads, so the next
//! sentence is generated while the current one is still being heard.
//!
//! Both queues are bounded in practice: the audio queue holds at most
//! [`AUDIO_AHEAD`] chunks, and the text queue cannot exceed one reply.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::Result;

use crate::tts::SpeechAudio;

/// Synthesised chunks waiting for playback.
const AUDIO_AHEAD: usize = 2;

pub trait Synthesize {
    fn synthesize(&self, text: &str) -> Result<SpeechAudio>;
}

/// An output device that can queue audio without gaps.
pub trait AudioSink {
    /// Queues audio, returning once it is close to the front of the queue or
    /// `cancel` is set.
    fn play(&mut self, audio: &SpeechAudio, cancel: &AtomicBool) -> Result<()>;
    /// Blocks until everything queued has been heard or `cancel` is set.
    fn drain(&mut self, cancel: &AtomicBool) -> Result<()>;
}

/// Opens a sink for one reply.
pub type OpenSink = Box<dyn FnMut() -> Result<Box<dyn AudioSink>> + Send>;

/// Identifies the reply a chunk belongs to.
#[derive(Clone, Debug)]
pub struct Utterance {
    pub turn: u64,
    pub cancel: Arc<AtomicBool>,
}

impl Utterance {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
}

#[derive(Debug, PartialEq)]
pub enum SpeechEvent {
    /// A chunk has reached the speaker.
    Speaking {
        turn: u64,
        text: String,
        duration: Duration,
    },
    Synthesized {
        turn: u64,
        characters: usize,
        took: Duration,
        audio: Duration,
    },
    Failed {
        turn: u64,
        error: String,
    },
    /// Everything for the reply has been heard, or it was cancelled.
    Done {
        turn: u64,
        cancelled: bool,
    },
}

enum Job {
    Speak(Utterance, String),
    Finish(Utterance),
}

enum Ready {
    Audio(Utterance, String, SpeechAudio, Duration),
    Finish(Utterance),
}

/// Handle used to queue speech. Dropping it shuts both threads down.
#[derive(Clone)]
pub struct SpeechPipeline {
    jobs: Sender<Job>,
}

impl SpeechPipeline {
    /// Starts the synthesis and playback threads.
    ///
    /// `load` runs on the synthesis thread because models need not be `Send`.
    pub fn start<S, L, E>(load: L, open_sink: OpenSink, events: E) -> Result<Self>
    where
        S: Synthesize,
        L: FnOnce() -> Result<S> + Send + 'static,
        E: Fn(SpeechEvent) + Send + Sync + 'static,
    {
        let (jobs, job_queue) = mpsc::channel();
        let (ready, ready_queue) = mpsc::sync_channel(AUDIO_AHEAD);
        let events = Arc::new(events);

        let synth_events = Arc::clone(&events);
        thread::Builder::new()
            .name("dm-synth".into())
            .spawn(move || synthesis_loop(load, &job_queue, &ready, &*synth_events))?;

        thread::Builder::new()
            .name("dm-playback".into())
            .spawn(move || playback_loop(open_sink, &ready_queue, &*events))?;

        Ok(Self { jobs })
    }

    /// Returns false if the pipeline threads have gone away.
    pub fn speak(&self, utterance: &Utterance, text: String) -> bool {
        self.jobs.send(Job::Speak(utterance.clone(), text)).is_ok()
    }

    /// Marks the end of a reply; [`SpeechEvent::Done`] follows its last chunk.
    pub fn finish(&self, utterance: &Utterance) -> bool {
        self.jobs.send(Job::Finish(utterance.clone())).is_ok()
    }
}

fn synthesis_loop<S, L>(
    load: L,
    jobs: &Receiver<Job>,
    ready: &SyncSender<Ready>,
    events: &dyn Fn(SpeechEvent),
) where
    S: Synthesize,
    L: FnOnce() -> Result<S>,
{
    let synthesizer = load().map_err(|error| format!("{error:#}"));
    let mut reported_turn = None;

    while let Ok(job) = jobs.recv() {
        let message = match job {
            Job::Finish(utterance) => Ready::Finish(utterance),
            Job::Speak(utterance, text) => {
                if utterance.cancelled() {
                    continue;
                }
                let turn = utterance.turn;
                let started = Instant::now();
                let result = match &synthesizer {
                    Ok(synthesizer) => {
                        synthesizer.synthesize(&text).map_err(|error| format!("{error:#}"))
                    }
                    Err(error) => Err(error.clone()),
                };
                match result {
                    Ok(audio) => {
                        let seconds =
                            audio.samples.len() as f64 / f64::from(audio.sample_rate.max(1));
                        let duration = Duration::from_secs_f64(seconds);
                        events(SpeechEvent::Synthesized {
                            turn,
                            characters: text.chars().count(),
                            took: started.elapsed(),
                            audio: duration,
                        });
                        Ready::Audio(utterance, text, audio, duration)
                    }
                    Err(error) => {
                        // One report per reply is enough.
                        if reported_turn != Some(turn) {
                            reported_turn = Some(turn);
                            events(SpeechEvent::Failed { turn, error });
                        }
                        continue;
                    }
                }
            }
        };

        if ready.send(message).is_err() {
            break;
        }
    }
}

fn playback_loop(mut open_sink: OpenSink, ready: &Receiver<Ready>, events: &dyn Fn(SpeechEvent)) {
    let mut sink: Option<(u64, Box<dyn AudioSink>)> = None;
    let mut failed_turn = None;

    while let Ok(message) = ready.recv() {
        match message {
            Ready::Audio(utterance, text, audio, duration) => {
                let turn = utterance.turn;
                // A cancelled reply's device stream must not outlive it.
                if sink.as_ref().is_some_and(|(owner, _)| *owner != turn) || utterance.cancelled() {
                    sink = None;
                }
                if utterance.cancelled() || failed_turn == Some(turn) {
                    continue;
                }

                let result = (|| {
                    if sink.is_none() {
                        sink = Some((turn, open_sink()?));
                    }
                    let Some((_, output)) = sink.as_mut() else { return Ok(()) };
                    events(SpeechEvent::Speaking { turn, text, duration });
                    output.play(&audio, &utterance.cancel)
                })();

                if let Err(error) = result {
                    sink = None;
                    failed_turn = Some(turn);
                    events(SpeechEvent::Failed { turn, error: format!("{error:#}") });
                }
                if utterance.cancelled() {
                    sink = None;
                }
            }
            Ready::Finish(utterance) => {
                if let Some((owner, mut output)) = sink.take()
                    && owner == utterance.turn
                    && !utterance.cancelled()
                    && let Err(error) = output.drain(&utterance.cancel)
                {
                    events(SpeechEvent::Failed { turn: owner, error: format!("{error:#}") });
                }
                events(SpeechEvent::Done {
                    turn: utterance.turn,
                    cancelled: utterance.cancelled(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct FakeSynth;

    impl Synthesize for FakeSynth {
        fn synthesize(&self, text: &str) -> Result<SpeechAudio> {
            anyhow::ensure!(text != "bad", "cannot say that");
            Ok(SpeechAudio { samples: vec![0.0; 100], sample_rate: 1000 })
        }
    }

    struct FakeSink(Arc<Mutex<Vec<&'static str>>>);

    impl AudioSink for FakeSink {
        fn play(&mut self, _: &SpeechAudio, _: &AtomicBool) -> Result<()> {
            self.0.lock().unwrap().push("play");
            Ok(())
        }
        fn drain(&mut self, _: &AtomicBool) -> Result<()> {
            self.0.lock().unwrap().push("drain");
            Ok(())
        }
    }

    fn harness() -> (SpeechPipeline, Receiver<SpeechEvent>, Arc<Mutex<Vec<&'static str>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let sink_log = Arc::clone(&log);
        let (sender, receiver) = mpsc::channel();
        let pipeline = SpeechPipeline::start(
            || Ok(FakeSynth),
            Box::new(move || {
                sink_log.lock().unwrap().push("open");
                Ok(Box::new(FakeSink(Arc::clone(&sink_log))) as Box<dyn AudioSink>)
            }),
            move |event| {
                let _ = sender.send(event);
            },
        )
        .unwrap();
        (pipeline, receiver, log)
    }

    fn utterance(turn: u64) -> Utterance {
        Utterance { turn, cancel: Arc::default() }
    }

    fn until_done(events: &Receiver<SpeechEvent>) -> Vec<SpeechEvent> {
        let mut seen = Vec::new();
        loop {
            let event = events.recv_timeout(Duration::from_secs(5)).expect("pipeline stalled");
            let done = matches!(event, SpeechEvent::Done { .. });
            seen.push(event);
            if done {
                return seen;
            }
        }
    }

    fn spoken(events: &[SpeechEvent]) -> Vec<&str> {
        events
            .iter()
            .filter_map(|event| match event {
                SpeechEvent::Speaking { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn plays_in_order_on_one_stream_then_reports_done() {
        let (pipeline, events, log) = harness();
        let reply = utterance(1);
        for text in ["one", "two", "three", "four"] {
            assert!(pipeline.speak(&reply, text.into()));
        }
        pipeline.finish(&reply);

        let seen = until_done(&events);
        assert_eq!(spoken(&seen), ["one", "two", "three", "four"]);
        assert_eq!(*log.lock().unwrap(), ["open", "play", "play", "play", "play", "drain"]);
        assert_eq!(seen.last(), Some(&SpeechEvent::Done { turn: 1, cancelled: false }));
    }

    #[test]
    fn a_cancelled_reply_is_silent_and_the_next_one_plays() {
        let (pipeline, events, _) = harness();
        let old = utterance(1);
        old.cancel.store(true, Ordering::Release);
        pipeline.speak(&old, "stale".into());
        pipeline.finish(&old);
        assert_eq!(until_done(&events), [SpeechEvent::Done { turn: 1, cancelled: true }]);

        let new = utterance(2);
        pipeline.speak(&new, "fresh".into());
        pipeline.finish(&new);
        assert_eq!(spoken(&until_done(&events)), ["fresh"]);
    }

    #[test]
    fn a_failed_chunk_is_reported_and_the_reply_still_completes() {
        let (pipeline, events, _) = harness();
        let reply = utterance(1);
        for text in ["bad", "bad", "good"] {
            pipeline.speak(&reply, text.into());
        }
        pipeline.finish(&reply);

        let seen = until_done(&events);
        let failures = seen.iter().filter(|e| matches!(e, SpeechEvent::Failed { .. })).count();
        assert_eq!(failures, 1);
        assert_eq!(spoken(&seen), ["good"]);
    }

    #[test]
    fn a_missing_voice_model_never_leaves_the_turn_hanging() {
        let (sender, receiver) = mpsc::channel();
        let pipeline = SpeechPipeline::start(
            || -> Result<FakeSynth> { anyhow::bail!("model missing") },
            Box::new(|| anyhow::bail!("unused")),
            move |event| {
                let _ = sender.send(event);
            },
        )
        .unwrap();
        let reply = utterance(1);
        pipeline.speak(&reply, "hello".into());
        pipeline.finish(&reply);
        let seen = until_done(&receiver);
        assert!(matches!(seen[0], SpeechEvent::Failed { .. }));
    }
}
