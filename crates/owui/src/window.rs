//! Window identity, creation settings, validation, and short-lived window control scopes.

// TODO(units): Centralize physical-to-logical conversion alongside atomic (surface_size, scale_factor) updates; keep line/page scroll deltas separate from pixel deltas.

use std::collections::VecDeque;
use std::error::Error;
use std::marker::PhantomData;

use thiserror::Error;

use crate::identity::{SessionDomain, WindowSlotKey};
use crate::input::CursorIcon;
use crate::layout::{Rect, Size};
use crate::platform::{PlatformWindow, SurfaceMetrics};

/// Validates a title string against interior NUL bytes (which cause panics in Wayland C-string FFI).
pub(crate) fn validate_title(title: &str) -> bool {
    !title.contains('\0')
}

/// Validates a requested logical window size (`> 0.0` and finite on both axes).
pub(crate) fn validate_requested_logical_size(size: Size) -> bool {
    size.is_positive()
}

/// Validates initial [`WindowOptions`] prior to allocating platform window or surface resources.
pub(crate) fn validate_window_options(options: &WindowOptions) -> Result<(), OpenWindowError> {
    if !validate_title(&options.title) {
        return Err(OpenWindowError::InvalidTitle);
    }
    if !validate_requested_logical_size(options.logical_size) {
        return Err(OpenWindowError::InvalidSize);
    }
    if let Some(min_size) = options.min_logical_size
        && (!validate_requested_logical_size(min_size)
            || min_size.width > options.logical_size.width
            || min_size.height > options.logical_size.height)
    {
        return Err(OpenWindowError::InvalidSize);
    }
    Ok(())
}

/// Session-scoped, generation-checked window identifier.
///
/// Holding a `WindowId` does not keep the window open. Operations on a closed or foreign
/// `WindowId` return `None` or `false` rather than panicking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowId {
    pub(crate) domain: SessionDomain,
    pub(crate) slot: WindowSlotKey,
}

/// Failures when opening a new window and initializing its presentation surface.
#[derive(Debug, Error)]
pub enum OpenWindowError {
    #[error("window logical size must be finite and positive")]
    InvalidSize,
    #[error("window title must not contain interior NUL characters")]
    InvalidTitle,
    #[error("platform failed to create native window")]
    CreateWindow(#[source] Box<dyn Error + Send + Sync>),
    #[error("failed to initialize window presentation surface")]
    CreateSurface(#[source] Box<dyn Error + Send + Sync>),
}

/// Failures when issuing a fallible runtime request to an existing window.
#[derive(Debug, Error)]
pub enum WindowRequestError {
    #[error("requested window size must be finite and positive")]
    InvalidSize,
    #[error("window title must not contain interior NUL characters")]
    InvalidTitle,
    #[error("operation was rejected by the platform")]
    Rejected(#[source] Box<dyn Error + Send + Sync>),
}

/// Initial settings used by [`crate::application::AppScope::open_window`] and
/// [`crate::application::AppScope::open_window_element`].
#[derive(Clone, Debug)]
pub struct WindowOptions {
    pub title: String,
    pub logical_size: Size,
    pub min_logical_size: Option<Size>,
    pub resizable: bool,
    pub decorations: bool,
    pub visible: bool,
}

impl WindowOptions {
    /// Creates options with the given `title` and a default logical size of `800.0 × 600.0`.
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            logical_size: Size::new(800.0, 600.0),
            min_logical_size: None,
            resizable: true,
            decorations: true,
            visible: true,
        }
    }

    pub fn size(mut self, width: f32, height: f32) -> Self {
        self.logical_size = Size::new(width, height);
        self
    }

    pub fn min_size(mut self, width: f32, height: f32) -> Self {
        self.min_logical_size = Some(Size::new(width, height));
        self
    }

    pub fn resizable(mut self, resizable: bool) -> Self {
        self.resizable = resizable;
        self
    }

    pub fn decorations(mut self, decorations: bool) -> Self {
        self.decorations = decorations;
        self
    }

    pub fn visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }
}

/// Lifecycle phase of a window entry within an application session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowPhase {
    /// Native window and surface exist; root factory is queued in `pending_mounts`.
    Mounting,
    /// Root content is mounted and active.
    Active,
    /// Admission is revoked; scheduled for turn-end unmount and physical destruction.
    Closing,
}

/// Session-owned window record bundling authoritative metrics, cursor/IME state, and the native window.
///
/// `platform` is `Some` while the native window is alive, and set to `None` immediately if the
/// platform reports `PlatformWindowEvent::Destroyed` so teardown never touches an invalidated
/// native resource.
pub(crate) struct WindowEntry {
    pub(crate) id: WindowId,
    pub(crate) phase: WindowPhase,
    pub(crate) title: String,
    pub(crate) metrics: SurfaceMetrics,
    pub(crate) is_focused: bool,
    pub(crate) requested_visible: bool,
    pub(crate) shown_after_mount: bool,
    desired_cursor: CursorIcon,
    applied_cursor: CursorIcon,
    desired_cursor_visible: bool,
    applied_cursor_visible: bool,
    pub(crate) ime_allowed: bool,
    pub(crate) ime_cursor_area: Option<Rect>,
    pub(crate) redraw_pending: bool,
    pub(crate) platform: Option<Box<dyn PlatformWindow>>,
}

impl WindowEntry {
    pub(crate) fn new(
        id: WindowId,
        options: &WindowOptions,
        platform: Box<dyn PlatformWindow>,
    ) -> Self {
        let metrics = platform.initial_metrics();
        Self {
            id,
            phase: WindowPhase::Mounting,
            title: options.title.clone(),
            metrics,
            is_focused: false,
            requested_visible: options.visible,
            shown_after_mount: false,
            desired_cursor: CursorIcon::Default,
            applied_cursor: CursorIcon::Default,
            desired_cursor_visible: true,
            applied_cursor_visible: true,
            ime_allowed: false,
            ime_cursor_area: None,
            redraw_pending: false,
            platform: Some(platform),
        }
    }

    pub(crate) fn is_admissible(&self) -> bool {
        self.phase != WindowPhase::Closing
    }

    pub(crate) fn apply_metrics(&mut self, metrics: SurfaceMetrics) -> bool {
        if self.metrics == metrics {
            return false;
        }
        let scale_changed =
            self.metrics.scale_factor().to_bits() != metrics.scale_factor().to_bits();
        self.metrics = metrics;

        if scale_changed
            && self.ime_allowed
            && let (Some(rect), Some(platform)) = (self.ime_cursor_area, self.platform.as_mut())
        {
            platform.set_ime_cursor_area(rect);
        }
        true
    }

    /// Commits any net cursor icon or visibility transition once at the end of a turn, avoiding
    /// redundant syscalls and `Leave(Default) -> Enter(Pointer)` cursor flicker between widgets.
    pub(crate) fn flush_cursor_state(&mut self) {
        if self.phase != WindowPhase::Active {
            return;
        }
        let Some(platform) = self.platform.as_mut() else {
            return;
        };
        if self.desired_cursor != self.applied_cursor {
            self.applied_cursor = self.desired_cursor;
            platform.set_cursor(self.desired_cursor);
        }
        if self.desired_cursor_visible != self.applied_cursor_visible {
            self.applied_cursor_visible = self.desired_cursor_visible;
            platform.set_cursor_visible(self.desired_cursor_visible);
        }
    }

    pub(crate) fn request_redraw(&mut self) {
        self.redraw_pending = true;
        if self.metrics.is_drawable()
            && let Some(platform) = self.platform.as_mut()
        {
            platform.request_redraw();
        }
    }
}

/// Short-lived control handle over one open window during an event-loop turn.
///
/// `WindowScope` assembles the window's record and turn-end close queue without exposing native
/// window handles or `winit` types. It is `!Send` and `!Sync` and cannot escape the callback turn.
pub struct WindowScope<'a> {
    pub(crate) entry: &'a mut WindowEntry,
    pub(crate) closing_queue: &'a mut VecDeque<WindowSlotKey>,
    pub(crate) _not_send_sync: PhantomData<*mut ()>,
}

impl WindowScope<'_> {
    pub(crate) fn new<'a>(
        entry: &'a mut WindowEntry,
        closing_queue: &'a mut VecDeque<WindowSlotKey>,
    ) -> WindowScope<'a> {
        WindowScope {
            entry,
            closing_queue,
            _not_send_sync: PhantomData,
        }
    }

    pub fn id(&self) -> WindowId {
        self.entry.id
    }

    pub fn title(&self) -> &str {
        &self.entry.title
    }

    /// Updates the window title after validating that it contains no interior NUL bytes.
    pub fn set_title(&mut self, title: impl Into<String>) -> Result<(), WindowRequestError> {
        let title = title.into();
        if !validate_title(&title) {
            return Err(WindowRequestError::InvalidTitle);
        }
        if self.entry.title == title {
            return Ok(());
        }
        if let Some(platform) = self.entry.platform.as_mut() {
            platform.set_title(&title)?;
        }
        self.entry.title = title;
        Ok(())
    }

    /// Returns the most recently confirmed logical surface size.
    pub fn surface_logical_size(&self) -> Size {
        self.entry.metrics.logical_size()
    }

    /// Requests a new logical surface size; any synchronous metric update from the platform
    /// is folded immediately into the window metrics.
    pub fn request_surface_size(&mut self, size: Size) -> Result<(), WindowRequestError> {
        if !validate_requested_logical_size(size) {
            return Err(WindowRequestError::InvalidSize);
        }
        if let Some(platform) = self.entry.platform.as_mut()
            && let Some(updated) = platform.request_surface_size(size)?
        {
            self.entry.apply_metrics(updated);
        }
        Ok(())
    }

    pub fn scale_factor(&self) -> f64 {
        self.entry.metrics.scale_factor()
    }

    pub fn set_minimized(&mut self, minimized: bool) {
        if let Some(platform) = self.entry.platform.as_mut() {
            platform.set_minimized(minimized);
        }
    }

    pub fn set_maximized(&mut self, maximized: bool) {
        if let Some(platform) = self.entry.platform.as_mut() {
            platform.set_maximized(maximized);
        }
    }

    pub fn focus_window(&mut self) {
        if let Some(platform) = self.entry.platform.as_mut() {
            platform.focus_window();
        }
    }

    pub fn set_cursor(&mut self, cursor: CursorIcon) {
        self.entry.desired_cursor = cursor;
    }

    pub fn set_cursor_visible(&mut self, visible: bool) {
        self.entry.desired_cursor_visible = visible;
    }

    pub fn set_ime_allowed(&mut self, allowed: bool) -> Result<(), WindowRequestError> {
        if self.entry.ime_allowed == allowed {
            return Ok(());
        }
        if let Some(platform) = self.entry.platform.as_mut() {
            platform.set_ime_allowed(allowed)?;
            if allowed && let Some(rect) = self.entry.ime_cursor_area {
                platform.set_ime_cursor_area(rect);
            }
        }
        self.entry.ime_allowed = allowed;
        Ok(())
    }

    /// Sets the IME candidate cursor area in window-content logical coordinates.
    ///
    /// When IME is not currently enabled on this window, the rectangle is cached and applied
    /// automatically upon the next successful `set_ime_allowed(true)` call.
    pub fn set_ime_cursor_area(&mut self, logical_rect: Rect) {
        if !logical_rect.is_valid() || self.entry.ime_cursor_area == Some(logical_rect) {
            return;
        }
        self.entry.ime_cursor_area = Some(logical_rect);
        if self.entry.ime_allowed
            && let Some(platform) = self.entry.platform.as_mut()
        {
            platform.set_ime_cursor_area(logical_rect);
        }
    }

    /// Immediately revokes further input/task admission for this window and schedules its
    /// unmount and physical destruction at the end of the current turn unit.
    pub fn close(&mut self) {
        if self.entry.phase != WindowPhase::Closing {
            self.entry.phase = WindowPhase::Closing;
            self.closing_queue.push_back(self.entry.id.slot);
        }
    }
}
