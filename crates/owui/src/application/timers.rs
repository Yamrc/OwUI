//! Deadline-ordered main-thread timers with overflow saturation and same-turn cancellation.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::{Duration, Instant};

use slotmap::SlotMap;

use crate::identity::{SessionDomain, TimerSlotKey};

use super::{AppScope, TimerId};

pub(crate) type TimerCallback = Box<dyn FnOnce(&mut AppScope)>;

struct TimerEntry {
    callback: TimerCallback,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeapItem {
    deadline: Instant,
    sequence: u64,
    slot: TimerSlotKey,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.deadline
            .cmp(&other.deadline)
            .then_with(|| self.sequence.cmp(&other.sequence))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Main-thread timer registry owned by one session.
pub(crate) struct Timers {
    domain: SessionDomain,
    entries: SlotMap<TimerSlotKey, TimerEntry>,
    heap: BinaryHeap<Reverse<HeapItem>>,
    next_sequence: u64,
}

impl Timers {
    pub(crate) fn new(domain: SessionDomain) -> Self {
        Self {
            domain,
            entries: SlotMap::with_key(),
            heap: BinaryHeap::new(),
            next_sequence: 0,
        }
    }

    /// Inserts a timer scheduled at `now + delay`.
    ///
    /// If `now.checked_add(delay)` overflows `Instant`, the callback remains stored under a
    /// valid [`TimerId`] so [`Self::cancel`] returns `true` and session teardown drops it cleanly,
    /// without pushing an unrepresentable deadline onto the heap.
    pub(crate) fn schedule(
        &mut self,
        now: Instant,
        delay: Duration,
        callback: TimerCallback,
    ) -> TimerId {
        let slot = self.entries.insert(TimerEntry { callback });
        if let Some(deadline) = now.checked_add(delay) {
            let sequence = self.next_sequence;
            self.next_sequence = self
                .next_sequence
                .checked_add(1)
                .expect("timer sequence counter exhausted");
            self.heap.push(Reverse(HeapItem {
                deadline,
                sequence,
                slot,
            }));
        }

        TimerId {
            domain: self.domain,
            slot,
        }
    }

    /// Removes a pending timer if `id` belongs to this session and has not yet fired.
    pub(crate) fn cancel(&mut self, id: TimerId) -> bool {
        if id.domain != self.domain {
            return false;
        }

        let removed = self.entries.remove(id.slot).is_some();
        if self.entries.is_empty() {
            self.heap.clear();
        } else if removed && self.heap.len() > self.entries.len().saturating_mul(2).max(64) {
            self.compact_heap();
        }

        removed
    }

    fn compact_heap(&mut self) {
        let entries = &self.entries;
        let live: Vec<Reverse<HeapItem>> = self
            .heap
            .drain()
            .filter(|Reverse(item)| entries.contains_key(item.slot))
            .collect();
        self.heap = BinaryHeap::from(live);
    }

    #[cfg(test)]
    pub(crate) fn heap_len(&self) -> usize {
        self.heap.len()
    }

    /// Returns the earliest live deadline, pruning any cancelled stale entries at the heap root.
    pub(crate) fn next_deadline(&mut self) -> Option<Instant> {
        while let Some(&Reverse(top)) = self.heap.peek() {
            if self.entries.contains_key(top.slot) {
                return Some(top.deadline);
            }
            self.heap.pop();
        }
        None
    }

    /// Pops one due timer whose deadline is `<= now` and was registered strictly before
    /// `cutoff_sequence` (preventing timers scheduled inside a timer callback with `Duration::ZERO`
    /// from spinning within the same timer drain pass).
    pub(crate) fn pop_due(&mut self, now: Instant, cutoff_sequence: u64) -> Option<TimerCallback> {
        while let Some(&Reverse(top)) = self.heap.peek() {
            if !self.entries.contains_key(top.slot) {
                self.heap.pop();
                continue;
            }
            if top.deadline > now || top.sequence >= cutoff_sequence {
                return None;
            }
            self.heap.pop();
            if let Some(entry) = self.entries.remove(top.slot) {
                return Some(entry.callback);
            }
        }
        None
    }

    pub(crate) fn current_sequence(&self) -> u64 {
        self.next_sequence
    }

    /// Returns a dead [`TimerId`] without allocating or mutating the timer table when scheduling
    /// is requested after session shutdown has already started.
    pub(crate) fn inert_id(&self) -> TimerId {
        TimerId {
            domain: self.domain,
            slot: TimerSlotKey::default(),
        }
    }

    /// Drops all pending timer callbacks immediately (invoked on `quit` and teardown).
    pub(crate) fn clear(&mut self) {
        self.heap.clear();
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_cutoff_prevents_zero_delay_spin_and_compacts_cancelled_tombstones() {
        let mut timers = Timers::new(SessionDomain::allocate());
        let now = Instant::now();

        let _first = timers.schedule(now, Duration::ZERO, Box::new(|_| {}));
        let cutoff = timers.current_sequence();
        let _reentrant = timers.schedule(now, Duration::ZERO, Box::new(|_| {}));

        assert!(timers.pop_due(now, cutoff).is_some());
        assert!(timers.pop_due(now, cutoff).is_none());
        assert!(timers.pop_due(now, timers.current_sequence()).is_some());

        let anchor = timers.schedule(now, Duration::from_secs(3600), Box::new(|_| {}));
        for i in 1..=200 {
            let transient = timers.schedule(now, Duration::from_secs(i), Box::new(|_| {}));
            assert!(timers.cancel(transient));
        }
        assert!(timers.heap_len() <= 64);
        assert!(timers.cancel(anchor));
        assert_eq!(timers.heap_len(), 0);
    }
}
