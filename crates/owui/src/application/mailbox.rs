//! Single-commit cross-thread mailbox ensuring admission and close share one lock boundary.

use std::any::Any;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::element::ElementId;
use crate::view::{Rebuild, ViewScope};
use crate::window::WindowId;

use super::{AppScope, PostError};

pub(crate) type AppTask = Box<dyn FnOnce(&mut AppScope) + Send>;
pub(crate) type NodeUpdateTask = Box<dyn FnOnce(&mut dyn Any, ViewScope<'_, ()>) -> Rebuild + Send>;

pub(crate) enum MailItem {
    App(AppTask),
    NodeUpdate {
        window: WindowId,
        target: ElementId,
        task: NodeUpdateTask,
    },
}

pub(crate) trait WakeSink: Send + Sync {
    fn wake(&self);
}

/// Single-lock mailbox ensuring `post` admission and `close` share one atomic commit point.
///
/// Arbitrary `FnOnce` mutations cannot be dropped without losing user state deltas; instead,
/// `Session::drain_mailbox_batch` executes all queued closures in a single batch and coalesces
/// tree reconciliation, layout, and spatial projection to run once at the end of the batch.
pub(crate) struct Mailbox {
    queue: Mutex<Option<VecDeque<MailItem>>>,
    waker: Arc<dyn WakeSink>,
}

impl Mailbox {
    pub(crate) fn new(waker: Arc<dyn WakeSink>) -> Self {
        Self {
            queue: Mutex::new(Some(VecDeque::new())),
            waker,
        }
    }

    pub(crate) fn post(&self, item: MailItem) -> Result<(), PostError> {
        let should_wake = {
            let mut guard = self
                .queue
                .lock()
                .expect("mailbox mutex must not be poisoned");
            let Some(queue) = guard.as_mut() else {
                drop(guard);
                drop(item);
                return Err(PostError::Closed);
            };
            let was_empty = queue.is_empty();
            queue.push_back(item);
            was_empty
        };

        if should_wake {
            self.waker.wake();
        }

        Ok(())
    }

    pub(crate) fn take_batch(&self) -> VecDeque<MailItem> {
        let mut guard = self
            .queue
            .lock()
            .expect("mailbox mutex must not be poisoned");
        guard.as_mut().map(std::mem::take).unwrap_or_default()
    }

    pub(crate) fn has_pending(&self) -> bool {
        let guard = self
            .queue
            .lock()
            .expect("mailbox mutex must not be poisoned");
        guard.as_ref().is_some_and(|queue| !queue.is_empty())
    }

    pub(crate) fn close(&self) {
        let remaining = self
            .queue
            .lock()
            .expect("mailbox mutex must not be poisoned")
            .take();
        drop(remaining);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;

    use super::*;
    use crate::application::Dispatcher;

    #[derive(Default)]
    struct CountingWake(AtomicUsize);

    impl WakeSink for CountingWake {
        fn wake(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct LockCheckingDrop {
        mailbox: Arc<Mailbox>,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for LockCheckingDrop {
        fn drop(&mut self) {
            // Re-acquiring `queue` inside `Drop` deadlocks if captures are dropped while locked.
            let _guard = self.mailbox.queue.lock().unwrap();
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn edge_triggered_wake_and_unlocked_drop_on_concurrent_close() {
        let waker = Arc::new(CountingWake::default());
        let mailbox = Arc::new(Mailbox::new(waker.clone()));
        let dispatcher = Dispatcher::new(mailbox.clone());
        let drops = Arc::new(AtomicUsize::new(0));

        // Edge-triggered wake fires only on `empty -> non-empty` transitions:
        assert_eq!(dispatcher.post(|_| {}), Ok(()));
        assert_eq!(dispatcher.post(|_| {}), Ok(()));
        assert_eq!(waker.0.load(Ordering::SeqCst), 1);
        assert_eq!(mailbox.take_batch().len(), 2);

        let guard0 = LockCheckingDrop {
            mailbox: mailbox.clone(),
            drops: drops.clone(),
        };
        assert_eq!(
            dispatcher.post(move |_| {
                let _keep = guard0;
            }),
            Ok(())
        );
        assert_eq!(waker.0.load(Ordering::SeqCst), 2);

        let barrier = Arc::new(Barrier::new(5));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let (b, d, m, dc) = (
                    barrier.clone(),
                    dispatcher.clone(),
                    mailbox.clone(),
                    drops.clone(),
                );
                thread::spawn(move || {
                    b.wait();
                    for _ in 0..32 {
                        let g = LockCheckingDrop {
                            mailbox: m.clone(),
                            drops: dc.clone(),
                        };
                        let _ = d.post(move |_| {
                            let _keep = g;
                        });
                    }
                })
            })
            .collect();

        barrier.wait();
        mailbox.close();
        for h in handles {
            h.join().unwrap();
        }

        let late = LockCheckingDrop {
            mailbox: mailbox.clone(),
            drops: drops.clone(),
        };
        assert_eq!(
            dispatcher.post(move |_| {
                let _keep = late;
            }),
            Err(PostError::Closed)
        );
        assert_eq!(drops.load(Ordering::SeqCst), 1 + 4 * 32 + 1);
    }
}
