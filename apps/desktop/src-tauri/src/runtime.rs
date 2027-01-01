//! State shared between commands, the listener and reply tasks.

use std::{
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use deskmate_assistant_core::{History, TurnRegistry};

const ECHO_TAIL: Duration = Duration::from_millis(1200);

#[derive(Default)]
struct Captions {
    current: String,
    previous: String,
    changed: Option<Instant>,
}

fn mentions_dots(text: &str) -> bool {
    text.to_ascii_lowercase().contains("dots")
}

pub struct Shared {
    pub turns: TurnRegistry,
    history: Mutex<History>,
    /// Recently spoken sentences, for echo rejection.
    captions: Mutex<Captions>,
    listening: AtomicBool,
    /// A start-up problem the user still needs to see.
    problem: Mutex<Option<String>>,
    started: Instant,
    request_started_ms: AtomicU64,
    pub replies: AtomicU64,
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            turns: TurnRegistry::default(),
            history: Mutex::default(),
            captions: Mutex::default(),
            listening: AtomicBool::new(false),
            problem: Mutex::default(),
            started: Instant::now(),
            request_started_ms: AtomicU64::new(0),
            replies: AtomicU64::new(0),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    pub fn history(&self) -> MutexGuard<'_, History> {
        lock(&self.history)
    }

    pub fn set_caption(&self, text: &str) {
        let mut captions = lock(&self.captions);
        captions.previous = std::mem::replace(&mut captions.current, text.to_owned());
        captions.changed = Some(Instant::now());
    }

    /// Whether the speaker may currently be saying the wake phrase itself.
    pub fn caption_mentions_wake_word(&self) -> bool {
        let captions = lock(&self.captions);
        // The previous sentence can still be audible just after it changes,
        // and the detector lags behind the audio.
        let lingering = captions.changed.is_some_and(|at| at.elapsed() < ECHO_TAIL);
        mentions_dots(&captions.current) || (lingering && mentions_dots(&captions.previous))
    }

    pub fn set_listening(&self, listening: bool) {
        self.listening.store(listening, Ordering::Release);
    }

    pub fn is_listening(&self) -> bool {
        self.listening.load(Ordering::Acquire)
    }

    pub fn set_problem(&self, problem: Option<String>) {
        *lock(&self.problem) = problem;
    }

    pub fn problem(&self) -> Option<String> {
        lock(&self.problem).clone()
    }

    pub fn uptime_seconds(&self) -> u64 {
        self.started.elapsed().as_secs()
    }

    pub fn mark_request(&self) {
        let now = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.request_started_ms.store(now, Ordering::Release);
    }

    pub fn since_request_ms(&self) -> u64 {
        let now = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        now.saturating_sub(self.request_started_ms.load(Ordering::Acquire))
    }
}
