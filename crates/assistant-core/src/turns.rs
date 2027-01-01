//! Ownership of the single in-flight reply, and its cancellation.

use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};

use tokio::sync::Notify;

/// One reply. Cancelling it never affects a later one.
#[derive(Debug)]
pub struct Turn {
    pub id: u64,
    pub cancel_flag: Arc<AtomicBool>,
    notify: Notify,
}

impl Turn {
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Acquire)
    }

    /// Resolves once the turn is cancelled.
    pub async fn cancelled(&self) {
        loop {
            // Register before checking, so a cancel in between is not missed.
            let notified = self.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }

    fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }
}

#[derive(Debug, Default)]
pub struct TurnRegistry {
    inner: Mutex<Inner>,
}

#[derive(Debug, Default)]
struct Inner {
    last_id: u64,
    current: Option<Arc<Turn>>,
}

impl TurnRegistry {
    /// Starts a turn, or returns `None` while another is in flight.
    pub fn begin(&self) -> Option<Arc<Turn>> {
        let mut inner = self.lock();
        if inner.current.is_some() {
            return None;
        }
        inner.last_id += 1;
        let turn = Arc::new(Turn {
            id: inner.last_id,
            cancel_flag: Arc::default(),
            notify: Notify::new(),
        });
        inner.current = Some(Arc::clone(&turn));
        Some(turn)
    }

    /// Releases the turn if it is still current. Stale ids are ignored.
    pub fn end(&self, id: u64) {
        let mut inner = self.lock();
        if inner.current.as_ref().is_some_and(|turn| turn.id == id) {
            inner.current = None;
        }
    }

    /// Cancels and releases the current turn.
    pub fn cancel(&self) {
        if let Some(turn) = self.lock().current.take() {
            turn.cancel();
        }
    }

    pub fn current_id(&self) -> Option<u64> {
        self.lock().current.as_ref().map(|turn| turn.id)
    }

    pub fn is_busy(&self) -> bool {
        self.lock().current.is_some()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        // The data stays valid even if a holder panicked.
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_turn_runs_at_a_time() {
        let turns = TurnRegistry::default();
        let first = turns.begin().unwrap();
        assert!(turns.begin().is_none());
        turns.end(first.id);
        assert!(turns.begin().is_some());
    }

    #[test]
    fn a_late_finish_from_a_cancelled_turn_changes_nothing() {
        let turns = TurnRegistry::default();
        let old = turns.begin().unwrap();
        turns.cancel();
        let new = turns.begin().unwrap();

        turns.end(old.id);

        assert!(turns.is_busy());
        assert!(old.is_cancelled());
        assert!(!new.is_cancelled());
    }

    #[tokio::test]
    async fn waiting_tasks_are_woken_by_cancellation() {
        let turns = Arc::new(TurnRegistry::default());
        let turn = turns.begin().unwrap();
        let waiter = tokio::spawn(async move { turn.cancelled().await });
        tokio::task::yield_now().await;
        turns.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(1), waiter).await.unwrap().unwrap();
    }
}
