//! Internal boundary between session/window orchestration and platform windowing + presentation.
//!
//! Stage 1 drives the same session and element-tree pipeline over two internal backends:
//! - A deterministic headless backend for unit and contract tests (no native windows or handles).
//! - The desktop `winit` + `softbuffer` backend on supported desktop targets.
//!
//! Neither `winit` nor `raw-window-handle` types escape this module.

pub(crate) mod software;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
pub(crate) mod winit_loop;

use crate::input::{CursorIcon, InputEvent};
use crate::layout::{Rect, Size};
use crate::scene::Scene;
use crate::window::{OpenWindowError, WindowOptions, WindowRequestError};

/// Verified physical surface dimensions and scale factor reported by the platform.
///
/// Construction guarantees `scale_factor` is finite and strictly positive and that the derived
/// [`Size`] in logical coordinates fits within finite nonnegative `f32` bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SurfaceMetrics {
    physical_width: u32,
    physical_height: u32,
    scale_factor: f64,
    logical_size: Size,
}

impl SurfaceMetrics {
    pub(crate) fn try_new(
        physical_width: u32,
        physical_height: u32,
        scale_factor: f64,
    ) -> Option<Self> {
        if !scale_factor.is_finite() || scale_factor <= 0.0 {
            return None;
        }

        let logical_size = Size::new(
            (f64::from(physical_width) / scale_factor) as f32,
            (f64::from(physical_height) / scale_factor) as f32,
        );
        if !logical_size.is_valid() {
            return None;
        }

        Some(Self {
            physical_width,
            physical_height,
            scale_factor,
            logical_size,
        })
    }

    pub(crate) fn physical_width(self) -> u32 {
        self.physical_width
    }

    pub(crate) fn physical_height(self) -> u32 {
        self.physical_height
    }

    pub(crate) fn scale_factor(self) -> f64 {
        self.scale_factor
    }

    pub(crate) fn is_drawable(self) -> bool {
        self.physical_width > 0 && self.physical_height > 0
    }

    pub(crate) fn logical_size(self) -> Size {
        self.logical_size
    }
}

/// Platform event normalized for consumption by one session window turn.
#[derive(Debug)]
pub(crate) enum PlatformWindowEvent {
    MetricsChanged(SurfaceMetrics),
    Focused(bool),
    Input(InputEvent),
    CloseRequested,
    Destroyed,
    RedrawRequested,
}

/// Cohesive per-window platform resource bundle.
///
/// Implementations that wrap both a presentation surface (e.g. `softbuffer::Surface`) and a native
/// window must declare the presentation surface field **before** the native window field so Rust's
/// drop order always releases the surface prior to destroying the window.
pub(crate) trait PlatformWindow {
    fn bind_window_id(&mut self, id: crate::window::WindowId) {
        let _ = id;
    }

    fn initial_metrics(&self) -> SurfaceMetrics;

    fn set_title(&mut self, title: &str) -> Result<(), WindowRequestError>;

    fn request_surface_size(
        &mut self,
        size: Size,
    ) -> Result<Option<SurfaceMetrics>, WindowRequestError>;

    fn set_visible(&mut self, visible: bool);
    fn set_minimized(&mut self, minimized: bool);
    fn set_maximized(&mut self, maximized: bool);
    fn focus_window(&mut self);

    fn set_cursor(&mut self, cursor: CursorIcon);
    fn set_cursor_visible(&mut self, visible: bool);

    fn set_ime_allowed(&mut self, allowed: bool) -> Result<(), WindowRequestError>;
    fn set_ime_cursor_area(&mut self, logical_rect: Rect);

    fn request_redraw(&mut self);

    fn present(
        &mut self,
        metrics: SurfaceMetrics,
        scene: &Scene,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>>;
}

/// Active event-loop capability passed into `AppScope` and `WindowScope` during a turn.
pub(crate) trait PlatformLoop {
    fn create_window(
        &mut self,
        options: &WindowOptions,
    ) -> Result<Box<dyn PlatformWindow>, OpenWindowError>;
}

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
pub(crate) struct WinitWakeSink {
    proxy: winit::event_loop::EventLoopProxy,
}

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
impl WinitWakeSink {
    pub(crate) fn new(proxy: winit::event_loop::EventLoopProxy) -> Self {
        Self { proxy }
    }
}

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
impl crate::application::WakeSink for WinitWakeSink {
    fn wake(&self) {
        self.proxy.wake_up();
    }
}
