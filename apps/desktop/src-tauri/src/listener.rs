//! The microphone thread. It owns the conversation state machine and only does
//! light work, so capture never stalls behind transcription or generation.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow};
use deskmate_assistant_core::{Conversation, Effect, Input, Phase, Status};
use deskmate_voice_engine::{
    AudioCapture, AudioResampler, KeywordDetector, SAMPLE_RATE, StreamingVad, WhisperRecognizer,
    stt::Transcription,
    turn::{TurnConfig, TurnEnd, TurnEvent, TurnRecorder},
};
use tauri::AppHandle;

use crate::{assistant::Assistant, config::Config, events, window};

/// Quiet time after a reply so its echo is not recorded.
const COOLDOWN: usize = SAMPLE_RATE as usize * 2 / 5;
/// How long the panel stays up to announce that Dots is ready.
const READY_NOTICE: Duration = Duration::from_secs(3);
const LEVEL_INTERVAL: Duration = Duration::from_millis(66);
const MICROPHONE_RETRIES: u32 = 5;

/// Requests from the panel.
#[derive(Clone, Copy, Debug)]
pub enum Control {
    Interrupt,
    Dismiss,
    /// Turn the microphone off, discarding anything in progress.
    Pause,
}

pub struct Handle {
    pub stop: Arc<AtomicBool>,
    pub control: Sender<Control>,
    pub thread: JoinHandle<()>,
}

/// Starts listening. A previous listener is joined on the new thread, so the
/// UI thread never blocks.
pub fn spawn(
    app: AppHandle,
    assistant: Assistant,
    config: Config,
    previous: Option<Handle>,
) -> Result<Handle> {
    let stop = Arc::new(AtomicBool::new(false));
    let (control, controls) = mpsc::channel();
    let thread_stop = Arc::clone(&stop);

    let thread = thread::Builder::new().name("dm-listener".into()).spawn(move || {
        if let Some(previous) = previous {
            let _ = previous.thread.join();
        }
        events::status(&app, "loading", None);
        window::show(&app);
        assistant.shared.set_listening(true);

        let result = run(&app, &assistant, &config, &thread_stop, &controls);
        assistant.shared.set_listening(false);
        thread_stop.store(true, Ordering::Release);

        match result {
            Ok(()) => {
                tracing::info!(target: "dm::audio", "Microphone released");
                events::status(&app, "stopped", None);
            }
            Err(error) => {
                tracing::error!(target: "dm::sys", "Listener stopped: {error:#}");
                window::show(&app);
                events::status(&app, "error", Some(&format!("{error:#}")));
            }
        }
    })?;

    Ok(Handle { stop, control, thread })
}

enum SttJob {
    Commit(u64, Vec<f32>),
    Snapshot(u64, u64, Vec<f32>),
    Finish(u64, Vec<f32>, Option<u64>),
}

enum SttReply {
    Partial(u64, Result<String>),
    Final(u64, Result<String>),
}

/// The Whisper thread. Dropping this waits for it, so the GPU context is
/// released before the process exits.
struct Transcriber {
    jobs: Option<Sender<SttJob>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Transcriber {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Loads Whisper on its own thread and transcribes jobs in order.
fn spawn_transcriber(model: std::path::PathBuf) -> Result<(Transcriber, Receiver<SttReply>)> {
    let (jobs, job_queue) = mpsc::channel::<SttJob>();
    let (replies, reply_queue) = mpsc::channel();
    let (ready, loaded) = mpsc::channel();

    let thread = thread::Builder::new().name("dm-whisper".into()).spawn(move || {
        let recognizer = match WhisperRecognizer::new(&model) {
            Ok(recognizer) => recognizer,
            Err(error) => {
                let _ = ready.send(Err(error));
                return;
            }
        };
        let _ = ready.send(Ok(()));

        let mut session = Transcription::new(recognizer);
        let mut current = 0;

        while let Ok(job) = job_queue.recv() {
            let generation = match &job {
                SttJob::Commit(g, _) | SttJob::Snapshot(g, _, _) | SttJob::Finish(g, _, _) => *g,
            };
            if generation != current {
                current = generation;
                session.reset();
            }

            let started = Instant::now();
            let reply = match job {
                SttJob::Commit(_, audio) => match session.commit(&audio) {
                    Ok(()) => continue,
                    Err(error) => SttReply::Final(generation, Err(error)),
                },
                SttJob::Snapshot(_, id, audio) => {
                    SttReply::Partial(generation, session.snapshot(id, &audio))
                }
                SttJob::Finish(_, audio, reuse) => {
                    let text = session.finish(&audio, reuse);
                    if let Ok(text) = &text {
                        tracing::info!(
                            target: "dm::stt",
                            ms = started.elapsed().as_millis(),
                            characters = text.chars().count(),
                            "Transcript ready"
                        );
                    }
                    SttReply::Final(generation, text)
                }
            };

            if replies.send(reply).is_err() {
                break;
            }
        }
    })?;

    loaded.recv().map_err(|_| anyhow!("The transcription thread stopped while loading"))??;

    Ok((Transcriber { jobs: Some(jobs), thread: Some(thread) }, reply_queue))
}

struct Microphone {
    capture: AudioCapture,
    resampler: AudioResampler,
}

impl Microphone {
    fn open() -> Result<Self> {
        let capture = AudioCapture::start()?;
        let resampler = AudioResampler::new(capture.sample_rate())?;
        Ok(Self { capture, resampler })
    }

    fn read(&mut self) -> Result<Option<Vec<f32>>> {
        let dropped = self.capture.take_dropped_chunks();
        if dropped > 0 {
            tracing::warn!(target: "dm::audio", chunks = dropped, "Input audio was dropped");
        }
        match self.capture.try_read_chunk()? {
            Some(chunk) => Ok(Some(self.resampler.push(&chunk)?)),
            None => Ok(None),
        }
    }

    /// Reopens the default device, for example after headphones disconnect.
    fn recover(stop: &AtomicBool) -> Result<Option<Self>> {
        let mut delay = Duration::from_millis(500);
        let mut attempt = 1;
        loop {
            thread::sleep(delay);
            if stop.load(Ordering::Acquire) {
                return Ok(None);
            }
            match Self::open() {
                Ok(microphone) => return Ok(Some(microphone)),
                Err(error) if attempt >= MICROPHONE_RETRIES => {
                    return Err(error.context("Could not reopen the microphone"));
                }
                Err(error) => {
                    tracing::warn!(target: "dm::audio", attempt, "Reopen failed: {error:#}");
                }
            }
            attempt += 1;
            delay *= 2;
        }
    }
}

struct Listener<'a> {
    app: &'a AppHandle,
    assistant: &'a Assistant,
    conversation: Conversation,
    detector: KeywordDetector,
    recorder: TurnRecorder<StreamingVad>,
    transcriber: Transcriber,
    barge_in: bool,
    /// Distinguishes recordings so late transcripts are ignored.
    generation: u64,
    snapshot_pending: bool,
    cooldown: usize,
    level_sent: Instant,
    hide_at: Option<Instant>,
}

impl Listener<'_> {
    /// Applies requests from the panel. Returns true if asked to pause.
    fn obey(&mut self, controls: &Receiver<Control>) -> bool {
        let mut paused = false;
        for control in controls.try_iter() {
            match control {
                Control::Interrupt => self.apply(Input::Interrupt),
                Control::Dismiss => self.apply(Input::Dismiss),
                Control::Pause => {
                    paused = true;
                    self.assistant.shared.turns.cancel();
                    events::audio_level(self.app, 0.0);
                }
            }
        }
        paused
    }

    fn apply(&mut self, input: Input) {
        let before = self.conversation.phase();
        let effects = self.conversation.handle(input);
        let after = self.conversation.phase();
        if before != after {
            tracing::info!(target: "dm::state", "{before:?} → {after:?}");
        }

        for effect in effects {
            match effect {
                Effect::ShowPanel => {
                    self.hide_at = None;
                    window::show(self.app);
                }
                Effect::HidePanel => window::hide(self.app),
                Effect::BeginRecording => {
                    self.hide_at = None;
                    self.generation += 1;
                    self.snapshot_pending = false;
                    self.recorder.reset();
                }
                Effect::ResetWakeDetector => self.detector.reset(),
                Effect::BeginCooldown => self.cooldown = 0,
                Effect::CancelResponse => {
                    self.assistant.shared.turns.cancel();
                    self.assistant.shared.set_caption("");
                }
                Effect::Submit(text) => {
                    let turns = &self.assistant.shared.turns;
                    // A new request always supersedes an unfinished reply.
                    turns.cancel();
                    if let Some(turn) = turns.begin() {
                        self.assistant.respond(self.app, turn, text);
                    }
                }
                Effect::Status(status) => {
                    events::status(self.app, status.as_str(), None);
                    if status == Status::WakeListening {
                        events::audio_level(self.app, 0.0);
                    }
                }
            }
        }
    }

    fn hear(&mut self, samples: &[f32]) -> Result<()> {
        match self.conversation.phase() {
            Phase::Standby => {
                if self.detector.push(samples) {
                    tracing::info!(target: "dm::wake", "Wake phrase detected");
                    self.assistant.warm_up();
                    self.apply(Input::WakeWord);
                }
            }
            Phase::Listening => self.record(samples)?,
            Phase::Transcribing => {}
            Phase::Responding => {
                if self.barge_in
                    && self.detector.push(samples)
                    && !self.assistant.shared.caption_mentions_wake_word()
                {
                    tracing::info!(target: "dm::wake", "Interrupted by wake phrase");
                    self.apply(Input::WakeWord);
                }
            }
            Phase::Cooldown => {
                self.cooldown += samples.len();
                if self.cooldown >= COOLDOWN {
                    self.apply(Input::CooldownElapsed);
                }
            }
        }
        Ok(())
    }

    fn record(&mut self, samples: &[f32]) -> Result<()> {
        if self.level_sent.elapsed() >= LEVEL_INTERVAL && !samples.is_empty() {
            let power = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            // Speech RMS is small; scale it into a useful visual range.
            events::audio_level(self.app, (power.sqrt() * 8.0).min(1.0));
            self.level_sent = Instant::now();
        }

        let generation = self.generation;
        for event in self.recorder.push(samples)? {
            match event {
                TurnEvent::SpeechStarted => {
                    tracing::info!(target: "dm::stt", "Speech started");
                }
                TurnEvent::Commit(audio) => self.send(SttJob::Commit(generation, audio))?,
                TurnEvent::Snapshot { id, audio } => {
                    // Skip live text while Whisper is still busy.
                    if !self.snapshot_pending {
                        self.snapshot_pending = true;
                        self.send(SttJob::Snapshot(generation, id, audio))?;
                    }
                }
                TurnEvent::Finished(end) => self.end_turn(end)?,
            }
        }
        Ok(())
    }

    fn end_turn(&mut self, end: TurnEnd) -> Result<()> {
        match end {
            TurnEnd::NoSpeech => {
                tracing::info!(target: "dm::stt", "Listening window closed without speech");
                self.apply(Input::HeardNothing);
            }
            TurnEnd::Heard { audio, reuse_snapshot, truncated } => {
                if truncated {
                    tracing::warn!(target: "dm::stt", "Request reached the length limit");
                }
                self.send(SttJob::Finish(self.generation, audio, reuse_snapshot))?;
                self.apply(Input::Heard);
            }
        }
        Ok(())
    }

    fn send(&self, job: SttJob) -> Result<()> {
        self.transcriber
            .jobs
            .as_ref()
            .and_then(|jobs| jobs.send(job).ok())
            .ok_or_else(|| anyhow!("The transcription thread stopped"))
    }

    fn receive(&mut self, reply: SttReply) {
        match reply {
            SttReply::Partial(generation, result) => {
                if generation != self.generation {
                    return;
                }
                self.snapshot_pending = false;
                let live =
                    matches!(self.conversation.phase(), Phase::Listening | Phase::Transcribing);
                match result {
                    Ok(text) if live && !text.is_empty() => {
                        events::transcription(self.app, &text, false);
                    }
                    Ok(_) => {}
                    Err(error) => tracing::warn!(target: "dm::stt", "Live text failed: {error:#}"),
                }
            }
            SttReply::Final(generation, result) => {
                if generation != self.generation || self.conversation.phase() != Phase::Transcribing
                {
                    return;
                }
                let text = match result {
                    Ok(text) => text,
                    Err(error) => {
                        tracing::error!(target: "dm::stt", "Transcription failed: {error:#}");
                        events::assistant_error(self.app, "Couldn't transcribe that. Try again.");
                        self.apply(Input::TranscriptionFailed);
                        return;
                    }
                };
                if !text.is_empty() {
                    events::transcription(self.app, &text, true);
                }
                self.apply(Input::Transcript(text));
            }
        }
    }
}

fn timed<T>(what: &'static str, load: impl FnOnce() -> Result<T>) -> Result<T> {
    let started = Instant::now();
    let value = load()?;
    tracing::info!(target: "dm::model", ms = started.elapsed().as_millis(), "{what} ready");
    Ok(value)
}

fn run(
    app: &AppHandle,
    assistant: &Assistant,
    config: &Config,
    stop: &AtomicBool,
    controls: &Receiver<Control>,
) -> Result<()> {
    // Load every model before opening the microphone, so no speech is lost.
    let detector = timed("Wake-word model", || KeywordDetector::new(&config.kws_dir))
        .context("Could not load the wake-word model")?;
    let vad = timed("Voice activity model", || StreamingVad::new(&config.vad_model))
        .context("Could not load the voice activity model")?;
    let (transcriber, replies) =
        timed("Whisper model", || spawn_transcriber(config.whisper_model.clone()))
            .context("Could not load the speech recognition model")?;

    if stop.load(Ordering::Acquire) {
        return Ok(());
    }

    let mut microphone = Microphone::open().context("Could not start the microphone")?;
    let turn_config = TurnConfig { end_silence: config.end_silence, ..TurnConfig::default() };
    let mut listener = Listener {
        app,
        assistant,
        conversation: Conversation::default(),
        detector,
        recorder: TurnRecorder::new(vad, turn_config),
        transcriber,
        barge_in: config.barge_in,
        generation: 0,
        snapshot_pending: false,
        cooldown: 0,
        level_sent: Instant::now(),
        hide_at: Some(Instant::now() + READY_NOTICE),
    };

    events::status(app, Status::WakeListening.as_str(), None);
    // The health check can finish before the panel is listening for events.
    if let Some(problem) = assistant.shared.problem() {
        events::assistant_error(app, &problem);
    }
    tracing::info!(target: "dm::wake", "Standing by. Say \"Hey Dots\"");

    let mut paused = false;

    loop {
        paused |= listener.obey(controls);
        if paused || stop.load(Ordering::Acquire) {
            break;
        }

        loop {
            match replies.try_recv() {
                Ok(reply) => listener.receive(reply),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err(anyhow!("The transcription thread stopped"));
                }
            }
        }

        if listener.conversation.phase() == Phase::Responding && !assistant.shared.turns.is_busy() {
            listener.apply(Input::ResponseFinished);
        }

        if listener.hide_at.is_some_and(|at| Instant::now() >= at) {
            listener.hide_at = None;
            if listener.conversation.phase() == Phase::Standby
                && assistant.shared.problem().is_none()
            {
                window::hide(app);
            }
        }

        match microphone.read() {
            Ok(Some(samples)) => listener.hear(&samples)?,
            Ok(None) => thread::sleep(Duration::from_millis(5)),
            Err(error) => {
                tracing::warn!(target: "dm::audio", "Microphone lost, reconnecting: {error:#}");
                listener.apply(Input::Dismiss);
                events::status(app, "loading", None);
                drop(microphone);
                match Microphone::recover(stop)? {
                    Some(recovered) => microphone = recovered,
                    None => return Ok(()),
                }
                events::status(app, Status::WakeListening.as_str(), None);
            }
        }
    }

    // A pause may have arrived together with the stop flag.
    paused |= listener.obey(controls);
    if paused {
        return Ok(());
    }

    // As before, stopping mid-sentence still delivers what was said.
    if listener.conversation.phase() == Phase::Listening
        && let TurnEnd::Heard { audio, reuse_snapshot, .. } = listener.recorder.finish()
    {
        listener.send(SttJob::Finish(listener.generation, audio, reuse_snapshot))?;
        listener.apply(Input::Heard);
    }
    while listener.conversation.phase() == Phase::Transcribing {
        match replies.recv_timeout(Duration::from_secs(30)) {
            Ok(reply) => listener.receive(reply),
            Err(_) => break,
        }
    }

    Ok(())
}
