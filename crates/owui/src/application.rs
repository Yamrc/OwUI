//! Application entry point, single-commit cross-thread mailbox, timers, and session scope.

pub(crate) mod mailbox;
pub(crate) mod session;
pub(crate) mod timers;

use std::any::Any;
use std::error::Error;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use thiserror::Error;

use crate::element::{Element, ElementId};
use crate::identity::{SessionDomain, TimerSlotKey};
use crate::platform::PlatformLoop;
use crate::view::{Rebuild, View, ViewScope};
use crate::window::{OpenWindowError, WindowId, WindowOptions, WindowScope};

pub(crate) use mailbox::{MailItem, Mailbox, WakeSink};
use session::state::AppState;

/// Session-scoped, generation-checked handle to a scheduled main-thread timer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimerId {
    pub(crate) domain: SessionDomain,
    pub(crate) slot: TimerSlotKey,
}

/// Failure when posting a closure to the main-thread [`Dispatcher`] or [`crate::view::ViewHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PostError {
    #[error("application mailbox is closed")]
    Closed,
}

/// Top-level operational failures returned by [`Application::run`].
#[derive(Debug, Error)]
pub enum RunError {
    #[error("failed to initialize platform event loop")]
    EventLoopInit(#[source] Box<dyn Error + Send + Sync>),
    #[error("platform event loop terminated with an error")]
    EventLoopRun(#[source] Box<dyn Error + Send + Sync>),
    #[error("application startup failed")]
    Startup(#[source] Box<dyn Error + Send + Sync>),
    #[error("presentation failed on window {window:?}")]
    Present {
        window: WindowId,
        #[source]
        source: Box<dyn Error + Send + Sync>,
    },
}

/// Cloneable, thread-safe handle for posting tasks back to the UI main thread.
#[derive(Clone)]
pub struct Dispatcher {
    mailbox: Arc<Mailbox>,
}

impl Dispatcher {
    pub(crate) fn new(mailbox: Arc<Mailbox>) -> Self {
        Self { mailbox }
    }

    /// Enqueues an application-level task onto the main-thread mailbox and requests a wake-up.
    ///
    /// `Ok(())` indicates only that the open mailbox accepted the task, not that it has executed.
    pub fn post(&self, task: impl FnOnce(&mut AppScope) + Send + 'static) -> Result<(), PostError> {
        self.mailbox.post(MailItem::App(Box::new(task)))
    }

    pub(crate) fn post_node_update(
        &self,
        window: WindowId,
        target: ElementId,
        task: impl FnOnce(&mut dyn Any, ViewScope<'_, ()>) -> Rebuild + Send + 'static,
    ) -> Result<(), PostError> {
        self.mailbox.post(MailItem::NodeUpdate {
            window,
            target,
            task: Box::new(task),
        })
    }
}

/// Framework-owned application launcher.
#[derive(Default)]
pub struct Application {
    _private: (),
}

impl Application {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes ownership of the calling main thread and drives the platform event loop.
    ///
    /// `startup` runs once when the platform is ready to create surfaces. If `startup` opens at
    /// least one window, the loop exits automatically once the last window closes; if `startup`
    /// intentionally opens zero windows, the loop waits until [`AppScope::quit`] is called (or
    /// until windows opened later all close).
    pub fn run(
        self,
        startup: impl FnOnce(&mut AppScope) -> Result<(), Box<dyn Error + Send + Sync>> + 'static,
    ) -> Result<(), RunError> {
        #[cfg(any(windows, target_os = "macos", target_os = "linux"))]
        {
            crate::platform::winit_loop::run_desktop(startup)
        }
        #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
        {
            let _ = startup;
            Err(RunError::EventLoopInit(
                "desktop event loop is unsupported on this target platform".into(),
            ))
        }
    }
}

/// Main-thread application capability scope active during startup, events, timers, and mailbox turns.
///
/// `AppScope` is thread-affine (`!Send` and `!Sync`) and cannot outlive its callback turn.
pub struct AppScope<'a> {
    state: &'a mut AppState,
    platform: &'a mut dyn PlatformLoop,
    _not_send_sync: PhantomData<*mut ()>,
}

impl<'a> AppScope<'a> {
    pub(crate) fn new(state: &'a mut AppState, platform: &'a mut dyn PlatformLoop) -> Self {
        Self {
            state,
            platform,
            _not_send_sync: PhantomData,
        }
    }

    /// Reborrows the scope with a shorter lifetime to allow sequential borrows without invariance traps.
    pub(crate) fn reborrow(&mut self) -> AppScope<'_> {
        AppScope {
            state: &mut *self.state,
            platform: &mut *self.platform,
            _not_send_sync: PhantomData,
        }
    }

    pub(crate) fn window_unchecked(&mut self, id: WindowId) -> WindowScope<'_> {
        self.state.window_unchecked(id)
    }

    pub(crate) fn is_window_admissible(&self, id: WindowId) -> bool {
        self.state.is_window_admissible(id)
    }

    /// Returns a thread-safe [`Dispatcher`] targeting this application session.
    pub fn dispatcher(&self) -> Dispatcher {
        self.state.dispatcher()
    }

    /// Creates a native window and presentation surface, scheduling the root [`View`] factory to
    /// mount at the immediate turn safe point.
    pub fn open_window<V: View>(
        &mut self,
        options: WindowOptions,
        create: impl FnOnce(&mut ViewScope<V>) -> V + 'static,
    ) -> Result<WindowId, OpenWindowError> {
        self.state.open_window(self.platform, options, create)
    }

    /// Creates a native window and presentation surface backed directly by a root [`Element`].
    pub fn open_window_element<E: Element>(
        &mut self,
        options: WindowOptions,
        create: impl FnOnce(&mut WindowScope) -> E + 'static,
    ) -> Result<WindowId, OpenWindowError> {
        self.state
            .open_window_element(self.platform, options, create)
    }

    /// Borrows short-lived control over an open window in this session.
    pub fn window(&mut self, id: WindowId) -> Option<WindowScope<'_>> {
        self.state.window_scope(id)
    }

    /// Requests closure of `id`, returning `true` if `id` was an active non-closing window in this session.
    pub fn close_window(&mut self, id: WindowId) -> bool {
        self.state.close_window(id)
    }

    /// Returns the number of active (mounting or live, non-closing) windows in this session.
    pub fn window_count(&self) -> usize {
        self.state.window_count()
    }

    /// Schedules `callback` to execute on the main thread after `delay`.
    ///
    /// Durations overflowing `Instant` saturation remain cancellable without panicking.
    pub fn schedule_after(
        &mut self,
        delay: Duration,
        callback: impl FnOnce(&mut AppScope) + 'static,
    ) -> TimerId {
        self.state.schedule_after(delay, Box::new(callback))
    }

    /// Cancels a pending timer before it executes, returning `true` if a pending timer was removed.
    pub fn cancel_timer(&mut self, timer: TimerId) -> bool {
        self.state.cancel_timer(timer)
    }

    /// Immediately closes the mailbox, cancels unmounted window factories and pending timers, and
    /// schedules orderly teardown of open windows at the end of the current turn unit.
    pub fn quit(&mut self) {
        self.state.quit();
    }
}
