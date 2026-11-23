//! Desktop `winit 0.31` event-loop driver and `softbuffer` presentation surface adapter.

use std::cell::RefCell;
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::cursor::CursorIcon as WinitCursorIcon;
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalPosition};
use winit::event::{
    ButtonSource, ElementState, Ime, MouseButton, MouseScrollDelta,
    PointerKind as WinitPointerKind, PointerSource, StartCause, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key as WinitKey, ModifiersState, NamedKey};
use winit::window::{
    ImeCapabilities, ImeEnableRequest, ImeHint, ImePurpose, ImeRequest, ImeRequestData,
    ImeRequestError, Window as WinitNativeWindow, WindowAttributes, WindowId as WinitWindowId,
};

use crate::application::session::{Session, WaitSchedule};
use crate::application::{AppScope, RunError};
use crate::input::{
    CursorIcon, InputEvent, KeyCode, Modifiers, PointerButton, PointerId, PointerKind, ScrollDelta,
};
use crate::layout::{Point, Rect, Size};
use crate::scene::Scene;
use crate::window::{OpenWindowError, WindowId, WindowOptions, WindowRequestError};

use super::software::rasterize_scene;
use super::{PlatformLoop, PlatformWindow, PlatformWindowEvent, SurfaceMetrics, WinitWakeSink};

/// Captures an error display chain from `!Send` / `!Sync` platform errors (such as
/// `softbuffer::SoftBufferError`) at the platform boundary so public error contracts remain
/// `Send + Sync + 'static`.
#[derive(Debug)]
struct PlatformDiagnosticError {
    message: String,
}

impl PlatformDiagnosticError {
    fn from_error(err: &dyn Error) -> Box<dyn Error + Send + Sync> {
        let mut message = err.to_string();
        let mut cursor = err.source();
        while let Some(cause) = cursor {
            message.push_str(": ");
            message.push_str(&cause.to_string());
            cursor = cause.source();
        }
        Box::new(Self { message })
    }
}

impl fmt::Display for PlatformDiagnosticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for PlatformDiagnosticError {}

type SoftContext = softbuffer::Context<Arc<dyn WinitNativeWindow>>;
type SoftSurface = softbuffer::Surface<Arc<dyn WinitNativeWindow>, Arc<dyn WinitNativeWindow>>;

struct WindowRouteEntry {
    window_id: WindowId,
    native: Arc<dyn WinitNativeWindow>,
    modifiers: Modifiers,
    pointer_positions: HashMap<PointerId, Point>,
    last_mouse_position: Option<Point>,
}

#[derive(Default)]
struct WindowRouteTable {
    entries: HashMap<WinitWindowId, WindowRouteEntry>,
    shared_context: Option<SoftContext>,
}

impl WindowRouteTable {
    fn register(
        &mut self,
        winit_id: WinitWindowId,
        window_id: WindowId,
        native: Arc<dyn WinitNativeWindow>,
    ) {
        self.entries.insert(
            winit_id,
            WindowRouteEntry {
                window_id,
                native,
                modifiers: Modifiers::empty(),
                pointer_positions: HashMap::new(),
                last_mouse_position: None,
            },
        );
    }

    fn unregister(&mut self, winit_id: WinitWindowId) {
        self.entries.remove(&winit_id);
        if self.entries.is_empty() {
            self.shared_context = None;
        }
    }

    fn create_surface(
        &mut self,
        window: &Arc<dyn WinitNativeWindow>,
    ) -> Result<SoftSurface, OpenWindowError> {
        if let Some(existing) = self.shared_context.as_ref()
            && let Ok(surface) = softbuffer::Surface::new(existing, Arc::clone(window))
        {
            return Ok(surface);
        }

        let context = softbuffer::Context::new(Arc::clone(window)).map_err(|err| {
            OpenWindowError::CreateSurface(PlatformDiagnosticError::from_error(&err))
        })?;
        let surface = softbuffer::Surface::new(&context, Arc::clone(window)).map_err(|err| {
            OpenWindowError::CreateSurface(PlatformDiagnosticError::from_error(&err))
        })?;
        self.shared_context = Some(context);
        Ok(surface)
    }
}

type SharedRoutes = Rc<RefCell<WindowRouteTable>>;

/// Cohesive per-window bundle owning the `softbuffer::Surface` and native `winit` window.
///
/// Field declaration order is load-bearing: `surface` MUST precede `window` so Rust drops the
/// presentation surface strictly before destroying the native window handle.
struct WinitWindow {
    surface: SoftSurface,
    window: Arc<dyn WinitNativeWindow>,
    initial_metrics: SurfaceMetrics,
    winit_id: WinitWindowId,
    routes: SharedRoutes,
    ime_cursor_area: Rect,
}

impl Drop for WinitWindow {
    fn drop(&mut self) {
        self.routes.borrow_mut().unregister(self.winit_id);
    }
}

impl WinitWindow {
    fn create(
        event_loop: &dyn ActiveEventLoop,
        routes: SharedRoutes,
        options: &WindowOptions,
    ) -> Result<Self, OpenWindowError> {
        let mut attrs = WindowAttributes::default()
            .with_title(options.title.clone())
            .with_surface_size(LogicalSize::new(
                f64::from(options.logical_size.width),
                f64::from(options.logical_size.height),
            ))
            .with_resizable(options.resizable)
            .with_decorations(options.decorations)
            .with_visible(false);

        if let Some(min_size) = options.min_logical_size {
            attrs = attrs.with_min_surface_size(LogicalSize::new(
                f64::from(min_size.width),
                f64::from(min_size.height),
            ));
        }

        let boxed_window = event_loop
            .create_window(attrs)
            .map_err(|err| OpenWindowError::CreateWindow(Box::new(err)))?;
        let window: Arc<dyn WinitNativeWindow> = Arc::from(boxed_window);
        let winit_id = window.id();

        let phys = window.surface_size();
        let scale = window.scale_factor();
        let initial_metrics =
            SurfaceMetrics::try_new(phys.width, phys.height, scale).ok_or_else(|| {
                OpenWindowError::CreateWindow(
                    format!(
                        "platform reported invalid initial surface metrics ({}x{} @ scale {scale})",
                        phys.width, phys.height
                    )
                    .into(),
                )
            })?;

        let surface = routes.borrow_mut().create_surface(&window)?;

        Ok(Self {
            surface,
            window,
            initial_metrics,
            winit_id,
            routes,
            ime_cursor_area: Rect::new(Point::ZERO, Size::new(1.0, 1.0)),
        })
    }

    fn ime_rect_data(rect: Rect) -> (winit::dpi::Position, winit::dpi::Size) {
        let pos = LogicalPosition::new(f64::from(rect.origin.x), f64::from(rect.origin.y)).into();
        let size = LogicalSize::new(
            f64::from(rect.size.width.max(1.0)),
            f64::from(rect.size.height.max(1.0)),
        )
        .into();
        (pos, size)
    }
}

impl PlatformWindow for WinitWindow {
    fn bind_window_id(&mut self, id: WindowId) {
        self.routes
            .borrow_mut()
            .register(self.winit_id, id, Arc::clone(&self.window));
    }

    fn initial_metrics(&self) -> SurfaceMetrics {
        self.initial_metrics
    }

    fn set_title(&mut self, title: &str) -> Result<(), WindowRequestError> {
        self.window.set_title(title);
        Ok(())
    }

    fn request_surface_size(
        &mut self,
        size: Size,
    ) -> Result<Option<SurfaceMetrics>, WindowRequestError> {
        let requested = LogicalSize::new(f64::from(size.width), f64::from(size.height));
        if let Some(applied_phys) = self.window.request_surface_size(requested.into()) {
            let scale = self.window.scale_factor();
            if let Some(updated) =
                SurfaceMetrics::try_new(applied_phys.width, applied_phys.height, scale)
            {
                return Ok(Some(updated));
            }
        }
        Ok(None)
    }

    fn set_visible(&mut self, visible: bool) {
        self.window.set_visible(visible);
    }

    fn set_minimized(&mut self, minimized: bool) {
        self.window.set_minimized(minimized);
    }

    fn set_maximized(&mut self, maximized: bool) {
        self.window.set_maximized(maximized);
    }

    fn focus_window(&mut self) {
        self.window.focus_window();
    }

    fn set_cursor(&mut self, cursor: CursorIcon) {
        let mapped = match cursor {
            CursorIcon::Default => WinitCursorIcon::Default,
            CursorIcon::Pointer => WinitCursorIcon::Pointer,
            CursorIcon::Text => WinitCursorIcon::Text,
            CursorIcon::Crosshair => WinitCursorIcon::Crosshair,
            CursorIcon::Grab => WinitCursorIcon::Grab,
            CursorIcon::Grabbing => WinitCursorIcon::Grabbing,
            CursorIcon::NotAllowed => WinitCursorIcon::NotAllowed,
            CursorIcon::ResizeHorizontal => WinitCursorIcon::EwResize,
            CursorIcon::ResizeVertical => WinitCursorIcon::NsResize,
        };
        self.window.set_cursor(mapped.into());
    }

    fn set_cursor_visible(&mut self, visible: bool) {
        self.window.set_cursor_visible(visible);
    }

    fn set_ime_allowed(&mut self, allowed: bool) -> Result<(), WindowRequestError> {
        let request = if allowed {
            let (pos, size) = Self::ime_rect_data(self.ime_cursor_area);
            let caps = ImeCapabilities::new()
                .with_hint_and_purpose()
                .with_cursor_area();
            let data = ImeRequestData::default()
                .with_hint_and_purpose(ImeHint::NONE, ImePurpose::Normal)
                .with_cursor_area(pos, size);
            let enable = ImeEnableRequest::new(caps, data)
                .expect("matching IME capabilities and request data");
            ImeRequest::Enable(enable)
        } else {
            ImeRequest::Disable
        };

        match self.window.request_ime_update(request) {
            Ok(()) => Ok(()),
            Err(ImeRequestError::AlreadyEnabled) if allowed => Ok(()),
            Err(ImeRequestError::NotEnabled) if !allowed => Ok(()),
            Err(err) => Err(WindowRequestError::Rejected(Box::new(err))),
        }
    }

    fn set_ime_cursor_area(&mut self, logical_rect: Rect) {
        self.ime_cursor_area = logical_rect;
        let (pos, size) = Self::ime_rect_data(logical_rect);
        let data = ImeRequestData::default().with_cursor_area(pos, size);
        let _ = self.window.request_ime_update(ImeRequest::Update(data));
    }

    fn request_redraw(&mut self) {
        self.window.request_redraw();
    }

    fn present(
        &mut self,
        metrics: SurfaceMetrics,
        scene: &Scene,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let (Some(width_nz), Some(height_nz)) = (
            NonZeroU32::new(metrics.physical_width()),
            NonZeroU32::new(metrics.physical_height()),
        ) else {
            return Ok(());
        };

        self.surface
            .resize(width_nz, height_nz)
            .map_err(|err| PlatformDiagnosticError::from_error(&err))?;

        let mut buffer = self
            .surface
            .buffer_mut()
            .map_err(|err| PlatformDiagnosticError::from_error(&err))?;

        rasterize_scene(&mut buffer, metrics, scene)
            .map_err(|err| -> Box<dyn Error + Send + Sync> { Box::new(err) })?;

        self.window.pre_present_notify();
        buffer
            .present()
            .map_err(|err| PlatformDiagnosticError::from_error(&err))?;

        Ok(())
    }
}

struct WinitPlatformLoop<'a> {
    event_loop: &'a dyn ActiveEventLoop,
    routes: &'a SharedRoutes,
}

impl PlatformLoop for WinitPlatformLoop<'_> {
    fn create_window(
        &mut self,
        options: &WindowOptions,
    ) -> Result<Box<dyn PlatformWindow>, OpenWindowError> {
        let window = WinitWindow::create(self.event_loop, Rc::clone(self.routes), options)?;
        Ok(Box::new(window))
    }
}

fn map_modifiers(state: ModifiersState) -> Modifiers {
    let mut out = Modifiers::empty();
    if state.shift_key() {
        out |= Modifiers::SHIFT;
    }
    if state.control_key() {
        out |= Modifiers::CTRL;
    }
    if state.alt_key() {
        out |= Modifiers::ALT;
    }
    if state.meta_key() {
        out |= Modifiers::SUPER;
    }
    out
}

/// Suppresses companion printable text on command shortcuts (`Super`, `Ctrl` without `Alt`, and
/// non-macOS `Alt` without `Ctrl`) while preserving `Ctrl+Alt` (`AltGr` on Windows/Linux) and
/// `Option` (`Alt`) symbol entry on macOS.
fn is_shortcut_suppressing_text(modifiers: Modifiers) -> bool {
    if modifiers.contains(Modifiers::SUPER) {
        return true;
    }
    let ctrl = modifiers.contains(Modifiers::CTRL);
    let alt = modifiers.contains(Modifiers::ALT);
    if ctrl && !alt {
        return true;
    }
    #[cfg(not(target_os = "macos"))]
    if alt && !ctrl {
        return true;
    }
    false
}

fn pointer_id_from_kind(kind: WinitPointerKind) -> PointerId {
    match kind {
        WinitPointerKind::Mouse => PointerId(0),
        WinitPointerKind::Touch(finger) => PointerId((1_u64 << 62) | (finger.into_raw() as u64)),
        WinitPointerKind::TabletTool(_) => PointerId(1_u64 << 61),
        WinitPointerKind::Unknown | _ => PointerId(1_u64 << 60),
    }
}

fn pointer_id_from_source(source: &PointerSource) -> PointerId {
    match source {
        PointerSource::Mouse => PointerId(0),
        PointerSource::Touch { finger_id, .. } => {
            PointerId((1_u64 << 62) | (finger_id.into_raw() as u64))
        }
        PointerSource::TabletTool { .. } => PointerId(1_u64 << 61),
        PointerSource::Unknown | _ => PointerId(1_u64 << 60),
    }
}

fn pointer_id_and_button(source: ButtonSource) -> (PointerId, PointerButton) {
    let pid = match &source {
        ButtonSource::Mouse(_) => PointerId(0),
        ButtonSource::Touch { finger_id, .. } => {
            PointerId((1_u64 << 62) | (finger_id.into_raw() as u64))
        }
        ButtonSource::TabletTool { .. } => PointerId(1_u64 << 61),
        ButtonSource::Unknown(_) | _ => PointerId(1_u64 << 60),
    };

    if let ButtonSource::Unknown(code) = source {
        return (pid, PointerButton::Other(code));
    }

    let btn = match source.mouse_button() {
        Some(MouseButton::Left) => PointerButton::Primary,
        Some(MouseButton::Right) => PointerButton::Secondary,
        Some(MouseButton::Middle) => PointerButton::Middle,
        Some(MouseButton::Back) => PointerButton::Back,
        Some(MouseButton::Forward) => PointerButton::Forward,
        Some(_) | None => PointerButton::Other(0),
    };
    (pid, btn)
}

fn physical_to_logical_point(pos: PhysicalPosition<f64>, scale_factor: f64) -> Option<Point> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return None;
    }
    let pt = Point::new((pos.x / scale_factor) as f32, (pos.y / scale_factor) as f32);
    pt.is_finite().then_some(pt)
}

fn map_logical_key(key: &WinitKey) -> Option<KeyCode> {
    match key {
        WinitKey::Named(named) => match named {
            NamedKey::Enter => Some(KeyCode::Enter),
            NamedKey::Escape => Some(KeyCode::Escape),
            NamedKey::Backspace => Some(KeyCode::Backspace),
            NamedKey::Delete => Some(KeyCode::Delete),
            NamedKey::Tab => Some(KeyCode::Tab),
            NamedKey::ArrowLeft => Some(KeyCode::ArrowLeft),
            NamedKey::ArrowRight => Some(KeyCode::ArrowRight),
            NamedKey::ArrowUp => Some(KeyCode::ArrowUp),
            NamedKey::ArrowDown => Some(KeyCode::ArrowDown),
            NamedKey::Home => Some(KeyCode::Home),
            NamedKey::End => Some(KeyCode::End),
            _ => None,
        },
        WinitKey::Character(text) => {
            let mut chars = text.chars();
            let first = chars.next()?;
            if first == ' ' && chars.next().is_none() {
                Some(KeyCode::Space)
            } else {
                Some(KeyCode::Character(first))
            }
        }
        WinitKey::Dead(Some(ch)) => Some(KeyCode::Character(*ch)),
        _ => None,
    }
}

struct DesktopAppHandler {
    session: Session,
    routes: SharedRoutes,
    exit_result: Rc<RefCell<Option<Result<(), RunError>>>>,
}

impl Drop for DesktopAppHandler {
    fn drop(&mut self) {
        let mut slot = self.exit_result.borrow_mut();
        if slot.is_none() {
            *slot = Some(self.session.take_result());
        }
    }
}

impl DesktopAppHandler {
    fn apply_wait_schedule(&mut self, event_loop: &dyn ActiveEventLoop) {
        let schedule = {
            let mut adapter = WinitPlatformLoop {
                event_loop,
                routes: &self.routes,
            };
            self.session.prepare_wait(&mut adapter, Instant::now())
        };

        match schedule {
            WaitSchedule::Exit => {
                *self.exit_result.borrow_mut() = Some(self.session.take_result());
                event_loop.exit();
            }
            WaitSchedule::Immediate => event_loop.set_control_flow(ControlFlow::Poll),
            WaitSchedule::Until(deadline) => {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
            }
            WaitSchedule::Indefinite => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }

    fn dispatch_platform_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window: WindowId,
        event: PlatformWindowEvent,
    ) {
        let mut adapter = WinitPlatformLoop {
            event_loop,
            routes: &self.routes,
        };
        self.session
            .handle_window_event(&mut adapter, Instant::now(), window, event);
    }
}

impl ApplicationHandler for DesktopAppHandler {
    fn new_events(&mut self, event_loop: &dyn ActiveEventLoop, cause: StartCause) {
        if matches!(
            cause,
            StartCause::ResumeTimeReached { .. }
                | StartCause::WaitCancelled { .. }
                | StartCause::Poll
        ) {
            let mut adapter = WinitPlatformLoop {
                event_loop,
                routes: &self.routes,
            };
            self.session.drain_due_timers(&mut adapter, Instant::now());
        }
    }

    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        {
            let mut adapter = WinitPlatformLoop {
                event_loop,
                routes: &self.routes,
            };
            self.session
                .run_startup_if_needed(&mut adapter, Instant::now());
        }
        self.apply_wait_schedule(event_loop);
    }

    fn proxy_wake_up(&mut self, event_loop: &dyn ActiveEventLoop) {
        let mut adapter = WinitPlatformLoop {
            event_loop,
            routes: &self.routes,
        };
        self.session
            .drain_mailbox_batch(&mut adapter, Instant::now());
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        winit_id: WinitWindowId,
        event: WindowEvent,
    ) {
        let route_snapshot = {
            let routes = self.routes.borrow();
            routes.entries.get(&winit_id).map(|entry| {
                (
                    entry.window_id,
                    Arc::clone(&entry.native),
                    entry.modifiers,
                    entry.last_mouse_position,
                )
            })
        };
        let Some((window_id, native, modifiers, last_mouse_pos)) = route_snapshot else {
            return;
        };

        match event {
            WindowEvent::SurfaceResized(phys_size) => {
                let scale = native.scale_factor();
                if let Some(metrics) =
                    SurfaceMetrics::try_new(phys_size.width, phys_size.height, scale)
                {
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::MetricsChanged(metrics),
                    );
                }
            }
            WindowEvent::ScaleFactorChanged {
                scale_factor,
                surface_size_writer,
            } => {
                let phys_size = surface_size_writer
                    .surface_size()
                    .unwrap_or_else(|_| native.surface_size());
                if let Some(metrics) =
                    SurfaceMetrics::try_new(phys_size.width, phys_size.height, scale_factor)
                {
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::MetricsChanged(metrics),
                    );
                }
            }
            WindowEvent::Focused(focused) => {
                self.dispatch_platform_event(
                    event_loop,
                    window_id,
                    PlatformWindowEvent::Focused(focused),
                );
            }
            WindowEvent::CloseRequested => {
                self.dispatch_platform_event(
                    event_loop,
                    window_id,
                    PlatformWindowEvent::CloseRequested,
                );
            }
            WindowEvent::Destroyed => {
                self.routes.borrow_mut().unregister(winit_id);
                self.dispatch_platform_event(event_loop, window_id, PlatformWindowEvent::Destroyed);
            }
            WindowEvent::RedrawRequested => {
                self.dispatch_platform_event(
                    event_loop,
                    window_id,
                    PlatformWindowEvent::RedrawRequested,
                );
            }
            WindowEvent::ModifiersChanged(next_mods) => {
                if let Some(entry) = self.routes.borrow_mut().entries.get_mut(&winit_id) {
                    entry.modifiers = map_modifiers(next_mods.state());
                }
            }
            WindowEvent::PointerEntered { position, kind, .. } => {
                let pid = pointer_id_from_kind(kind);
                if let Some(pt) = physical_to_logical_point(position, native.scale_factor()) {
                    if let Some(entry) = self.routes.borrow_mut().entries.get_mut(&winit_id) {
                        entry.pointer_positions.insert(pid, pt);
                        if pid == PointerId(0) {
                            entry.last_mouse_position = Some(pt);
                        }
                    }
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::Input(InputEvent::Pointer {
                            id: pid,
                            kind: PointerKind::Enter,
                            position: pt,
                            modifiers,
                        }),
                    );
                }
            }
            WindowEvent::PointerMoved {
                position, source, ..
            } => {
                let pid = pointer_id_from_source(&source);
                if let Some(pt) = physical_to_logical_point(position, native.scale_factor()) {
                    if let Some(entry) = self.routes.borrow_mut().entries.get_mut(&winit_id) {
                        entry.pointer_positions.insert(pid, pt);
                        if pid == PointerId(0) {
                            entry.last_mouse_position = Some(pt);
                        }
                    }
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::Input(InputEvent::Pointer {
                            id: pid,
                            kind: PointerKind::Move,
                            position: pt,
                            modifiers,
                        }),
                    );
                }
            }
            WindowEvent::PointerLeft { position, kind, .. } => {
                let pid = pointer_id_from_kind(kind);
                // Unconditionally remove `pid` so monotonic touch `FingerId`s never leak even on
                // platforms where `PointerLeft` carries `Some(position)`.
                let cached_pt = self
                    .routes
                    .borrow_mut()
                    .entries
                    .get_mut(&winit_id)
                    .and_then(|entry| entry.pointer_positions.remove(&pid));
                let pt = position
                    .and_then(|phys| physical_to_logical_point(phys, native.scale_factor()))
                    .or(cached_pt)
                    .or(last_mouse_pos)
                    .unwrap_or(Point::ZERO);

                self.dispatch_platform_event(
                    event_loop,
                    window_id,
                    PlatformWindowEvent::Input(InputEvent::Pointer {
                        id: pid,
                        kind: PointerKind::Leave,
                        position: pt,
                        modifiers,
                    }),
                );
            }
            WindowEvent::PointerButton {
                state,
                position,
                button,
                ..
            } => {
                let (pid, btn) = pointer_id_and_button(button);
                if let Some(pt) = physical_to_logical_point(position, native.scale_factor()) {
                    if let Some(entry) = self.routes.borrow_mut().entries.get_mut(&winit_id) {
                        entry.pointer_positions.insert(pid, pt);
                        if pid == PointerId(0) {
                            entry.last_mouse_position = Some(pt);
                        }
                    }
                    let kind = match state {
                        ElementState::Pressed => PointerKind::Down(btn),
                        ElementState::Released => PointerKind::Up(btn),
                    };
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::Input(InputEvent::Pointer {
                            id: pid,
                            kind,
                            position: pt,
                            modifiers,
                        }),
                    );
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let Some(scroll_pos) = last_mouse_pos else {
                    return;
                };
                let mapped_delta = match delta {
                    MouseScrollDelta::LineDelta(x, y) => {
                        let pt = Point::new(x, y);
                        pt.is_finite().then_some(ScrollDelta::Lines(pt))
                    }
                    MouseScrollDelta::PixelDelta(phys) => {
                        physical_to_logical_point(phys, native.scale_factor())
                            .map(ScrollDelta::Pixels)
                    }
                    _ => None,
                };
                if let Some(scroll_delta) = mapped_delta {
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::Input(InputEvent::Scroll {
                            position: scroll_pos,
                            delta: scroll_delta,
                            modifiers,
                        }),
                    );
                }
            }
            WindowEvent::KeyboardInput {
                event: key_event,
                is_synthetic,
                ..
            } => {
                if is_synthetic {
                    return;
                }
                let pressed = key_event.state == ElementState::Pressed;
                let printable_text = (pressed && !is_shortcut_suppressing_text(modifiers))
                    .then_some(key_event.text.as_ref())
                    .flatten()
                    .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
                    .map(|s| s.as_str().to_owned());

                if let Some(code) = map_logical_key(&key_event.logical_key) {
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::Input(InputEvent::Key {
                            code,
                            pressed,
                            repeat: key_event.repeat,
                            modifiers,
                            text: printable_text,
                        }),
                    );
                } else if let Some(committed) = printable_text {
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::Input(InputEvent::Text(committed)),
                    );
                }
            }
            WindowEvent::Ime(ime_event) => match ime_event {
                Ime::Preedit(text, cursor) => {
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::Input(InputEvent::ImePreedit { text, cursor }),
                    );
                }
                Ime::Commit(text) => {
                    if !text.is_empty() {
                        self.dispatch_platform_event(
                            event_loop,
                            window_id,
                            PlatformWindowEvent::Input(InputEvent::Text(text)),
                        );
                    }
                }
                Ime::Disabled => {
                    self.dispatch_platform_event(
                        event_loop,
                        window_id,
                        PlatformWindowEvent::Input(InputEvent::ImePreedit {
                            text: String::new(),
                            cursor: None,
                        }),
                    );
                }
                Ime::Enabled | Ime::DeleteSurrounding { .. } => {}
            },
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &dyn ActiveEventLoop) {
        if self.session.app_state.mailbox.has_pending() {
            let mut adapter = WinitPlatformLoop {
                event_loop,
                routes: &self.routes,
            };
            self.session
                .drain_mailbox_batch(&mut adapter, Instant::now());
        }
        self.apply_wait_schedule(event_loop);
    }
}

/// Initializes the desktop `winit` event loop and drives `Session` until exit.
pub(crate) fn run_desktop(
    startup: impl FnOnce(&mut AppScope) -> Result<(), Box<dyn Error + Send + Sync>> + 'static,
) -> Result<(), RunError> {
    let event_loop = EventLoop::new().map_err(|err| RunError::EventLoopInit(Box::new(err)))?;
    let waker = Arc::new(WinitWakeSink::new(event_loop.create_proxy()));
    let session = Session::new(waker, Instant::now(), startup);
    let exit_result = Rc::new(RefCell::new(None));
    let handler = DesktopAppHandler {
        session,
        routes: Rc::new(RefCell::new(WindowRouteTable::default())),
        exit_result: Rc::clone(&exit_result),
    };

    event_loop
        .run_app(handler)
        .map_err(|err| RunError::EventLoopRun(Box::new(err)))?;

    exit_result.borrow_mut().take().unwrap_or(Ok(()))
}
