//! Main-thread turn-unit session coordinator, batch settlement, and bounded wave convergence.

pub(crate) mod content;
pub(crate) mod state;

use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

use slotmap::SecondaryMap;

use crate::identity::WindowSlotKey;
use crate::platform::{PlatformLoop, PlatformWindowEvent};
use crate::window::{WindowId, WindowPhase};

use super::mailbox::{MailItem, WakeSink};
use super::{AppScope, RunError};
use content::WindowContent;
use state::AppState;

type StartupFn = Box<dyn FnOnce(&mut AppScope) -> Result<(), Box<dyn Error + Send + Sync>>>;

/// Maximum internal logical cascade waves executed within one settlement cycle before breaking
/// stationary pointer hover oscillations.
const MAX_SETTLEMENT_WAVES: usize = 8;

/// What the platform loop should do before blocking for external events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitSchedule {
    /// Known remaining mailbox or multi-window mount work exists; yield briefly and advance again.
    Immediate,
    /// Block until the next scheduled timer deadline or external wake/window event.
    Until(Instant),
    /// Block indefinitely until an external wake or window event arrives.
    Indefinite,
    /// Tear down the platform loop and exit `Application::run`.
    Exit,
}

/// Top-level turn coordinator driving [`AppState`] and per-window [`WindowContent`].
pub(crate) struct Session {
    pub(crate) app_state: AppState,
    pub(crate) contents: SecondaryMap<WindowSlotKey, WindowContent>,
    startup: Option<StartupFn>,
    terminal_error: Option<RunError>,
}

impl Session {
    pub(crate) fn new(
        waker: Arc<dyn WakeSink>,
        now: Instant,
        startup: impl FnOnce(&mut AppScope) -> Result<(), Box<dyn Error + Send + Sync>> + 'static,
    ) -> Self {
        Self {
            app_state: AppState::new(waker, now),
            contents: SecondaryMap::new(),
            startup: Some(Box::new(startup)),
            terminal_error: None,
        }
    }

    fn advance_clock(&mut self, now: Instant) {
        if now > self.app_state.clock_now {
            self.app_state.clock_now = now;
        }
    }

    pub(crate) fn run_startup_if_needed(&mut self, platform: &mut dyn PlatformLoop, now: Instant) {
        self.advance_clock(now);
        let Some(startup) = self.startup.take() else {
            return;
        };

        let result = {
            let mut scope = AppScope::new(&mut self.app_state, platform);
            startup(&mut scope)
        };
        match result {
            Ok(()) => {
                self.finish_turn_unit(platform);
            }
            Err(err) => {
                self.fail_and_shutdown(platform, RunError::Startup(err));
            }
        }
    }

    /// Consumes one bounded snapshot of queued mailbox items, flushing immediate window close/mount
    /// lifecycle transitions when triggered while coalescing tree reconciliation, layout, and
    /// spatial projection to run once at the end of the batch.
    pub(crate) fn drain_mailbox_batch(&mut self, platform: &mut dyn PlatformLoop, now: Instant) {
        self.advance_clock(now);
        if self.app_state.exiting {
            return;
        }

        let batch = self.app_state.mailbox.take_batch();
        if batch.is_empty() {
            return;
        }

        for item in batch {
            if self.app_state.exiting {
                drop(item);
                continue;
            }
            match item {
                MailItem::App(task) => {
                    let mut scope = AppScope::new(&mut self.app_state, platform);
                    task(&mut scope);
                }
                MailItem::NodeUpdate {
                    window,
                    target,
                    task,
                } => {
                    if window.domain == self.app_state.domain
                        && self
                            .app_state
                            .windows
                            .get(window.slot)
                            .is_some_and(|entry| entry.phase == WindowPhase::Active)
                        && let Some(content) = self.contents.get_mut(window.slot)
                    {
                        let scope = AppScope::new(&mut self.app_state, platform);
                        content.run_node_update(target, task, scope);
                    } else {
                        drop(task);
                    }
                }
            }

            self.flush_immediate_lifecycle(platform);
        }

        self.settle_active_windows_and_sync(platform);
    }

    /// Fires all timers due at or before `now` registered prior to entering this pass, coalescing
    /// visual tree settlement across timers sharing the same deadline.
    pub(crate) fn drain_due_timers(&mut self, platform: &mut dyn PlatformLoop, now: Instant) {
        self.advance_clock(now);
        if self.app_state.exiting {
            return;
        }

        let cutoff = self.app_state.timers.current_sequence();
        let mut fired_any = false;

        while !self.app_state.exiting {
            let Some(callback) = self
                .app_state
                .timers
                .pop_due(self.app_state.clock_now, cutoff)
            else {
                break;
            };
            fired_any = true;
            {
                let mut scope = AppScope::new(&mut self.app_state, platform);
                callback(&mut scope);
            }
            self.flush_immediate_lifecycle(platform);
        }

        if fired_any {
            self.settle_active_windows_and_sync(platform);
        }
    }

    /// Handles one normalized platform event targeting `window`.
    pub(crate) fn handle_window_event(
        &mut self,
        platform: &mut dyn PlatformLoop,
        now: Instant,
        window: WindowId,
        event: PlatformWindowEvent,
    ) {
        self.advance_clock(now);
        if window.domain != self.app_state.domain || self.app_state.exiting {
            return;
        }
        let Some(phase) = self.app_state.windows.get(window.slot).map(|e| e.phase) else {
            return;
        };

        match event {
            PlatformWindowEvent::MetricsChanged(metrics) => {
                if let Some(entry) = self.app_state.windows.get_mut(window.slot)
                    && entry.phase != WindowPhase::Closing
                {
                    let changed = entry.apply_metrics(metrics);
                    if changed && let Some(content) = self.contents.get_mut(window.slot) {
                        content.mark_redraw_needed();
                    }
                }
                if phase == WindowPhase::Active {
                    self.finish_turn_unit(platform);
                }
            }
            PlatformWindowEvent::Focused(focused) => {
                if let Some(entry) = self.app_state.windows.get_mut(window.slot)
                    && entry.phase != WindowPhase::Closing
                {
                    entry.is_focused = focused;
                }
                if phase == WindowPhase::Active {
                    self.settle_window_converged(platform, window.slot);
                    let still_active = self
                        .app_state
                        .windows
                        .get(window.slot)
                        .is_some_and(|e| e.phase == WindowPhase::Active);
                    if still_active && let Some(content) = self.contents.get_mut(window.slot) {
                        let scope = AppScope::new(&mut self.app_state, platform);
                        content.set_window_focused(scope, focused);
                    }
                    self.finish_turn_unit(platform);
                }
            }
            PlatformWindowEvent::Input(input_event) => {
                if phase != WindowPhase::Active {
                    return;
                }
                self.settle_window_converged(platform, window.slot);

                let is_still_active = self
                    .app_state
                    .windows
                    .get(window.slot)
                    .is_some_and(|e| e.phase == WindowPhase::Active);
                if is_still_active && let Some(content) = self.contents.get_mut(window.slot) {
                    let scope = AppScope::new(&mut self.app_state, platform);
                    content.route_input(scope, input_event);
                }
                self.finish_turn_unit(platform);
            }
            PlatformWindowEvent::CloseRequested => {
                let _ = self.app_state.close_window(window);
                self.finish_turn_unit(platform);
            }
            PlatformWindowEvent::Destroyed => {
                if let Some(entry) = self.app_state.windows.get_mut(window.slot) {
                    let _ = entry.platform.take();
                }
                let _ = self.app_state.close_window(window);
                self.finish_turn_unit(platform);
            }
            PlatformWindowEvent::RedrawRequested => {
                if phase != WindowPhase::Active {
                    return;
                }
                self.present_window(platform, window);
                self.finish_turn_unit(platform);
            }
        }
    }

    fn present_window(&mut self, platform: &mut dyn PlatformLoop, window: WindowId) {
        self.settle_window_converged(platform, window.slot);

        let Some(metrics) = self
            .app_state
            .windows
            .get_mut(window.slot)
            .filter(|e| e.phase == WindowPhase::Active)
            .map(|e| {
                e.redraw_pending = false;
                e.metrics
            })
        else {
            return;
        };

        if !metrics.is_drawable() {
            if let Some(content) = self.contents.get_mut(window.slot) {
                content.mark_redraw_needed();
            }
            return;
        }

        let Some(content) = self.contents.get_mut(window.slot) else {
            return;
        };
        let scene = content.prepare_scene();
        let present_result = self
            .app_state
            .windows
            .get_mut(window.slot)
            .and_then(|entry| entry.platform.as_mut().map(|pw| pw.present(metrics, scene)))
            .unwrap_or(Ok(()));

        if let Err(source) = present_result {
            self.fail_and_shutdown(platform, RunError::Present { window, source });
        }
    }

    /// Settles `slot` until logical quiescence or `MAX_SETTLEMENT_WAVES`.
    ///
    /// On the final cap wave, stationary pointer hover re-evaluation is suppressed so pathological
    /// `:hover` resize oscillations settle into a consistent laid-out state without spinning CPU.
    fn settle_window_converged(&mut self, platform: &mut dyn PlatformLoop, slot: WindowSlotKey) {
        for wave in 0..MAX_SETTLEMENT_WAVES {
            if self.app_state.exiting {
                return;
            }
            let Some(metrics) = self
                .app_state
                .windows
                .get(slot)
                .filter(|e| e.phase == WindowPhase::Active)
                .map(|e| e.metrics)
            else {
                return;
            };
            let Some(content) = self.contents.get_mut(slot) else {
                return;
            };
            if !content.has_pending_logical_work(metrics) {
                return;
            }

            let allow_stationary_hover = wave + 1 < MAX_SETTLEMENT_WAVES;
            let scope = AppScope::new(&mut self.app_state, platform);
            content.settle_logical(scope, allow_stationary_hover);
            self.process_closing_windows(platform);
        }
    }

    fn has_pending_internal_work(&self) -> bool {
        if self.app_state.exiting {
            return !self.app_state.closing_queue.is_empty();
        }
        if !self.app_state.closing_queue.is_empty() || !self.app_state.pending_mounts.is_empty() {
            return true;
        }
        self.app_state.windows.iter().any(|(slot, entry)| {
            entry.phase == WindowPhase::Active
                && self
                    .contents
                    .get(slot)
                    .is_some_and(|content| content.has_pending_logical_work(entry.metrics))
        })
    }

    fn sync_window_platform_state(&mut self) {
        if self.app_state.exiting {
            return;
        }
        for (slot, entry) in &mut self.app_state.windows {
            if entry.phase != WindowPhase::Active {
                continue;
            }
            entry.flush_cursor_state();
            if entry.metrics.is_drawable()
                && !entry.redraw_pending
                && self
                    .contents
                    .get(slot)
                    .is_some_and(WindowContent::is_redraw_needed)
            {
                entry.request_redraw();
            }
        }
    }

    /// Fast-path window lifecycle check executed between batched tasks: $O(1)$ no-op when neither
    /// `closing_queue` nor `pending_mounts` was touched by the task.
    fn flush_immediate_lifecycle(&mut self, platform: &mut dyn PlatformLoop) {
        if !self.app_state.closing_queue.is_empty() {
            self.process_closing_windows(platform);
        }
        if !self.app_state.exiting && !self.app_state.pending_mounts.is_empty() {
            self.mount_pending_snapshot(platform);
        }
        self.check_auto_exit_on_last_window(platform);
    }

    fn mount_pending_snapshot(&mut self, platform: &mut dyn PlatformLoop) {
        let mount_count = self.app_state.pending_mounts.len();
        for _ in 0..mount_count {
            if self.app_state.exiting {
                self.app_state.pending_mounts.clear();
                break;
            }
            let Some(pending) = self.app_state.pending_mounts.pop_front() else {
                break;
            };
            let Some(initial_focused) = self
                .app_state
                .windows
                .get(pending.slot)
                .filter(|entry| entry.phase == WindowPhase::Mounting)
                .map(|entry| entry.is_focused)
            else {
                drop(pending.factory);
                continue;
            };

            let window_id = WindowId {
                domain: self.app_state.domain,
                slot: pending.slot,
            };
            let mut content = {
                let scope = AppScope::new(&mut self.app_state, platform);
                (pending.factory)(window_id, scope)
            };
            if let Some(entry) = self.app_state.windows.get(pending.slot) {
                content
                    .interaction
                    .set_initial_window_focused(entry.is_focused || initial_focused);
            }

            let still_mounting = !self.app_state.exiting
                && self
                    .app_state
                    .windows
                    .get(pending.slot)
                    .is_some_and(|entry| entry.phase == WindowPhase::Mounting);

            if still_mounting {
                let scope = AppScope::new(&mut self.app_state, platform);
                content.settle_logical(scope, true);
            }

            let became_active = !self.app_state.exiting
                && self
                    .app_state
                    .windows
                    .get(pending.slot)
                    .is_some_and(|entry| entry.phase == WindowPhase::Mounting);

            if became_active {
                self.contents.insert(pending.slot, content);
                if let Some(entry) = self.app_state.windows.get_mut(pending.slot) {
                    entry.phase = WindowPhase::Active;
                    if entry.requested_visible && !entry.shown_after_mount {
                        entry.shown_after_mount = true;
                        if let Some(pw) = entry.platform.as_mut() {
                            pw.set_visible(true);
                        }
                    }
                }
            } else {
                let scope = AppScope::new(&mut self.app_state, platform);
                content.close(scope);
            }

            self.process_closing_windows(platform);
        }
    }

    fn settle_active_windows_and_sync(&mut self, platform: &mut dyn PlatformLoop) {
        if !self.app_state.exiting {
            let active_slots: Vec<WindowSlotKey> =
                self.app_state
                    .windows
                    .iter()
                    .filter_map(|(slot, entry)| {
                        (entry.phase == WindowPhase::Active
                            && self.contents.get(slot).is_some_and(|content| {
                                content.has_pending_logical_work(entry.metrics)
                            }))
                        .then_some(slot)
                    })
                    .collect();
            for slot in active_slots {
                if self.app_state.exiting {
                    break;
                }
                self.settle_window_converged(platform, slot);
            }
        }

        self.sync_window_platform_state();
        self.check_auto_exit_on_last_window(platform);
    }

    fn check_auto_exit_on_last_window(&mut self, platform: &mut dyn PlatformLoop) {
        if !self.app_state.exiting
            && self.app_state.had_any_window
            && self.app_state.windows.is_empty()
            && self.app_state.pending_mounts.is_empty()
        {
            self.app_state.quit();
            self.process_closing_windows(platform);
        }
    }

    fn finish_turn_unit(&mut self, platform: &mut dyn PlatformLoop) {
        self.flush_immediate_lifecycle(platform);
        self.settle_active_windows_and_sync(platform);
    }

    fn process_closing_windows(&mut self, platform: &mut dyn PlatformLoop) {
        while let Some(slot) = self.app_state.closing_queue.pop_front() {
            if !self.app_state.windows.contains_key(slot) {
                continue;
            }
            self.app_state
                .pending_mounts
                .retain(|pending| pending.slot != slot);

            if let Some(mut content) = self.contents.remove(slot) {
                let scope = AppScope::new(&mut self.app_state, platform);
                content.close(scope);
            }

            let removed = self.app_state.windows.remove(slot);
            drop(removed);
        }
    }

    fn fail_and_shutdown(&mut self, platform: &mut dyn PlatformLoop, error: RunError) {
        if self.terminal_error.is_none() {
            self.terminal_error = Some(error);
        }
        self.app_state.quit();
        self.process_closing_windows(platform);
    }

    /// Advances due timers and remaining internal work prior to blocking in the platform event loop.
    pub(crate) fn prepare_wait(
        &mut self,
        platform: &mut dyn PlatformLoop,
        now: Instant,
    ) -> WaitSchedule {
        self.advance_clock(now);
        if !self.app_state.exiting
            && self
                .app_state
                .timers
                .next_deadline()
                .is_some_and(|d| d <= self.app_state.clock_now)
        {
            self.drain_due_timers(platform, self.app_state.clock_now);
        }
        if !self.app_state.exiting && self.has_pending_internal_work() {
            self.finish_turn_unit(platform);
        }
        if self.app_state.exiting {
            self.process_closing_windows(platform);
            return WaitSchedule::Exit;
        }
        if self.app_state.mailbox.has_pending() || self.has_pending_internal_work() {
            return WaitSchedule::Immediate;
        }
        match self.app_state.timers.next_deadline() {
            Some(deadline) => WaitSchedule::Until(deadline),
            None => WaitSchedule::Indefinite,
        }
    }

    pub(crate) fn take_result(&mut self) -> Result<(), RunError> {
        match self.terminal_error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
