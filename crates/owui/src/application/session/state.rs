//! Application-wide window registry, mount/close queues, timers, and shutdown admission state.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use slotmap::SlotMap;

use crate::application::mailbox::{Mailbox, WakeSink};
use crate::application::timers::{TimerCallback, Timers};
use crate::application::{AppScope, Dispatcher, TimerId};
use crate::element::Element;
use crate::identity::{SessionDomain, WindowSlotKey};
use crate::platform::PlatformLoop;
use crate::view::{View, ViewNode, ViewScope};
use crate::window::{
    OpenWindowError, WindowEntry, WindowId, WindowOptions, WindowPhase, WindowScope,
    validate_window_options,
};

use super::content::WindowContent;

pub(crate) type RootFactory = Box<dyn FnOnce(WindowId, AppScope<'_>) -> WindowContent>;

pub(crate) struct PendingMount {
    pub(crate) slot: WindowSlotKey,
    pub(crate) factory: RootFactory,
}

/// Application-wide state physically disjoint from per-window [`WindowContent`] so callbacks inside
/// one window can mutably access [`AppScope`] and any [`WindowScope`] without `RefCell`.
pub(crate) struct AppState {
    pub(crate) domain: SessionDomain,
    pub(crate) windows: SlotMap<WindowSlotKey, WindowEntry>,
    pub(crate) pending_mounts: VecDeque<PendingMount>,
    pub(crate) closing_queue: VecDeque<WindowSlotKey>,
    pub(crate) timers: Timers,
    pub(crate) mailbox: Arc<Mailbox>,
    pub(crate) clock_now: Instant,
    pub(crate) had_any_window: bool,
    pub(crate) exiting: bool,
}

impl AppState {
    pub(crate) fn new(waker: Arc<dyn WakeSink>, now: Instant) -> Self {
        let domain = SessionDomain::allocate();
        Self {
            domain,
            windows: SlotMap::with_key(),
            pending_mounts: VecDeque::new(),
            closing_queue: VecDeque::new(),
            timers: Timers::new(domain),
            mailbox: Arc::new(Mailbox::new(waker)),
            clock_now: now,
            had_any_window: false,
            exiting: false,
        }
    }

    pub(crate) fn dispatcher(&self) -> Dispatcher {
        Dispatcher::new(Arc::clone(&self.mailbox))
    }

    pub(crate) fn window_count(&self) -> usize {
        self.windows
            .values()
            .filter(|entry| entry.phase != WindowPhase::Closing)
            .count()
    }

    pub(crate) fn is_window_admissible(&self, id: WindowId) -> bool {
        !self.exiting
            && id.domain == self.domain
            && self
                .windows
                .get(id.slot)
                .is_some_and(WindowEntry::is_admissible)
    }

    pub(crate) fn open_window<V: View>(
        &mut self,
        platform: &mut dyn PlatformLoop,
        options: WindowOptions,
        create: impl FnOnce(&mut ViewScope<V>) -> V + 'static,
    ) -> Result<WindowId, OpenWindowError> {
        self.open_window_with_factory(
            platform,
            options,
            Box::new(move |window_id, app_scope| {
                let root_node = ViewNode::new(create, None);
                WindowContent::mount_root(window_id, root_node, app_scope)
            }),
        )
    }

    pub(crate) fn open_window_element<E: Element>(
        &mut self,
        platform: &mut dyn PlatformLoop,
        options: WindowOptions,
        create: impl FnOnce(&mut WindowScope) -> E + 'static,
    ) -> Result<WindowId, OpenWindowError> {
        self.open_window_with_factory(
            platform,
            options,
            Box::new(move |window_id, mut app_scope| {
                let element = {
                    let mut win_scope = app_scope.window_unchecked(window_id);
                    create(&mut win_scope)
                };
                WindowContent::mount_root(window_id, element, app_scope)
            }),
        )
    }

    fn open_window_with_factory(
        &mut self,
        platform: &mut dyn PlatformLoop,
        options: WindowOptions,
        factory: RootFactory,
    ) -> Result<WindowId, OpenWindowError> {
        validate_window_options(&options)?;
        if self.exiting {
            return Err(OpenWindowError::CreateWindow(
                "application is shutting down".into(),
            ));
        }

        let mut platform_window = platform.create_window(&options)?;
        let domain = self.domain;
        let slot = self.windows.insert_with_key(|slot| {
            let id = WindowId { domain, slot };
            platform_window.bind_window_id(id);
            WindowEntry::new(id, &options, platform_window)
        });
        let id = WindowId { domain, slot };
        self.had_any_window = true;
        self.pending_mounts
            .push_back(PendingMount { slot, factory });

        Ok(id)
    }

    pub(crate) fn window_scope(&mut self, id: WindowId) -> Option<WindowScope<'_>> {
        if id.domain != self.domain {
            return None;
        }
        let entry = self.windows.get_mut(id.slot)?;
        if !entry.is_admissible() {
            return None;
        }
        Some(WindowScope::new(entry, &mut self.closing_queue))
    }

    /// Internal lookup used by scopes bound to an actively executing callback of `id`
    /// (including while `id` itself just requested `close()` earlier in the same callback).
    pub(crate) fn window_unchecked(&mut self, id: WindowId) -> WindowScope<'_> {
        assert_eq!(id.domain, self.domain, "foreign WindowId in internal scope");
        let entry = self
            .windows
            .get_mut(id.slot)
            .expect("executing window retains its WindowEntry until turn teardown");
        WindowScope::new(entry, &mut self.closing_queue)
    }

    pub(crate) fn close_window(&mut self, id: WindowId) -> bool {
        if id.domain != self.domain {
            return false;
        }
        let Some(entry) = self.windows.get_mut(id.slot) else {
            return false;
        };
        if entry.phase == WindowPhase::Closing {
            return false;
        }
        entry.phase = WindowPhase::Closing;
        self.closing_queue.push_back(id.slot);
        true
    }

    pub(crate) fn schedule_after(&mut self, delay: Duration, callback: TimerCallback) -> TimerId {
        if self.exiting {
            drop(callback);
            return self.timers.inert_id();
        }
        self.timers.schedule(self.clock_now, delay, callback)
    }

    pub(crate) fn cancel_timer(&mut self, timer: TimerId) -> bool {
        self.timers.cancel(timer)
    }

    /// Immediately seals the mailbox, drops unmounted factories and unfired timers, and marks all
    /// remaining open windows for turn-end teardown.
    pub(crate) fn quit(&mut self) {
        if self.exiting {
            return;
        }
        self.exiting = true;
        self.mailbox.close();
        self.pending_mounts.clear();
        self.timers.clear();

        let active_slots: Vec<WindowSlotKey> = self
            .windows
            .iter()
            .filter_map(|(slot, entry)| (entry.phase != WindowPhase::Closing).then_some(slot))
            .collect();
        for slot in active_slots {
            if let Some(entry) = self.windows.get_mut(slot) {
                entry.phase = WindowPhase::Closing;
            }
            self.closing_queue.push_back(slot);
        }
    }
}
