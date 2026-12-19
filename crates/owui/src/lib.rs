#![forbid(unsafe_code)]
//! Framework-owned desktop UI engine, unified [`element::Element`] lifecycle, and stateful
//! [`view::View`] composition.
//!
//! # Minimal Usage Flow
//!
//! ```no_run
//! use owui::application::Application;
//! use owui::color::Color;
//! use owui::element::{Element, IntoElement, MountScope};
//! use owui::layout::{Constraints, LayoutPass, Point, Rect, Size};
//! use owui::scene::Canvas;
//! use owui::view::{BuildScope, View};
//! use owui::window::WindowOptions;
//!
//! struct SolidSurface(Color);
//!
//! impl Element for SolidSurface {
//!     type State = ();
//!
//!     fn mount(&mut self, _scope: &mut MountScope) -> Self::State {}
//!
//!     fn layout(&mut self, _: &mut (), _: &mut LayoutPass, constraints: Constraints) -> Size {
//!         constraints.max()
//!     }
//!
//!     fn paint(&self, _: &(), canvas: &mut Canvas, size: Size) {
//!         canvas.fill_rect(Rect::new(Point::ZERO, size), self.0);
//!     }
//! }
//!
//! struct AppRoot;
//!
//! impl View for AppRoot {
//!     fn build(&self, _scope: &BuildScope<Self>) -> impl IntoElement {
//!         SolidSurface(Color::rgb8(0x18, 0x1E, 0x2C))
//!     }
//! }
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     Application::new().run(|app| {
//!         app.open_window(WindowOptions::new("OwUI").size(480.0, 320.0), |_| AppRoot)?;
//!         Ok(())
//!     })?;
//!     Ok(())
//! }
//! ```
//!
//! # Architecture Overview
//!
//! - [`application::Application::run`] owns the main-thread event loop and coordinates open windows,
//!   timers, and a single-commit cross-thread mailbox ([`application::Dispatcher`]).
//! - [`window::WindowScope`] exposes short-lived window operations during callbacks without leaking
//!   native window handles or event-loop types.
//! - [`element::Element`] is the single extension primitive shared equally by built-in and
//!   downstream custom controls. Contract violations fail-stop via assertions rather than
//!   propagating recoverable `ElementError` values across lifecycle callbacks.
//! - [`view::View`] layers ergonomic stateful composition, typed single-target [`view::Action`]
//!   callbacks with mandatory [`view::Rebuild`] tracking, and thread-safe [`view::ViewHandle`]
//!   updates directly on top of [`element::Element`].
//! - Logical settlement (reconciliation, layout, shared spatial projection, interaction cleanup,
//!   and post-order unmounting) runs independently of `RedrawRequested` so minimized, hidden, or
//!   zero-sized windows continue making progress.
//!
//! # Thread Affinity of Scopes
//!
//! Turn-bound scopes such as [`application::AppScope`], [`window::WindowScope`], and
//! [`view::ViewScope`] are strictly thread-affine (`!Send` and `!Sync`) and cannot be moved to
//! background threads; cross-thread work must go through [`application::Dispatcher`] or
//! [`view::ViewHandle`]:
//!
//! ```compile_fail
//! use owui::application::AppScope;
//!
//! fn require_send<T: Send>() {}
//! require_send::<AppScope<'_>>();
//! ```
//!
//! ```compile_fail
//! use owui::window::WindowScope;
//!
//! fn require_send<T: Send>() {}
//! require_send::<WindowScope<'_>>();
//! ```

mod identity;
mod platform;

pub mod application;
pub mod color;
pub mod element;
pub mod geometry;
pub mod input;
pub mod layout;
pub mod scene;
pub mod units;
pub mod view;
pub mod window;
