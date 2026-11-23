//! Normalized input events, route phases, cursor icons, and element event dispatch scopes.

pub(crate) mod pointer;
pub(crate) mod routing;

use std::marker::PhantomData;
use std::rc::Rc;

use bitflags::bitflags;

use crate::application::AppScope;
use crate::element::ElementId;
use crate::element::payload::DirtyFlags;
use crate::layout::Point;
use crate::view::Action;
use crate::window::{WindowId, WindowScope};

pub(crate) use routing::WindowInteraction;
use routing::{DispatchEffect, QueuedAction};

/// Identifies one pointer stream (mouse or touch contact) independently of platform representation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PointerId(pub u64);

/// Mouse or stylus button identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointerButton {
    Primary,
    Secondary,
    Middle,
    Back,
    Forward,
    Other(u16),
}

/// Transition kind of a pointer event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerKind {
    Move,
    Down(PointerButton),
    Up(PointerButton),
    /// Synthesized or platform-originated termination of hover and pointer capture.
    Cancel,
    /// Pointer entered the target element's interactive hit region.
    Enter,
    /// Pointer left the target element's interactive hit region.
    Leave,
}

/// Scroll wheel or touchpad delta unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScrollDelta {
    /// Logical pixel displacement.
    Pixels(Point),
    /// Discrete line/column displacement (not divided by DPI scale factor).
    Lines(Point),
}

/// Logical key identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyCode {
    Enter,
    Space,
    Escape,
    Backspace,
    Delete,
    Tab,
    ArrowLeft,
    ArrowRight,
    ArrowUp,
    ArrowDown,
    Home,
    End,
    Character(char),
}

bitflags! {
    /// Active keyboard modifier state accompanying an input event.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Modifiers: u8 {
        const SHIFT = 1 << 0;
        const CTRL  = 1 << 1;
        const ALT   = 1 << 2;
        const SUPER = 1 << 3;
    }
}

/// Standard cursor icon requested on a window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CursorIcon {
    #[default]
    Default,
    Pointer,
    Text,
    Crosshair,
    Grab,
    Grabbing,
    NotAllowed,
    ResizeHorizontal,
    ResizeVertical,
}

/// Stage of the capture-target-bubble dispatch path currently visiting an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventPhase {
    Capture,
    Target,
    Bubble,
}

/// Whether dispatch continues along the remaining capture/bubble path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Propagation {
    #[default]
    Continue,
    Stop,
}

/// Normalized input event delivered to [`crate::element::Element::event`].
///
/// Positional coordinates are expressed in window-content logical units; element-local
/// coordinates for the currently visited node are queried from [`EventDispatch::local_position`].
#[derive(Clone, Debug, PartialEq)]
pub enum InputEvent {
    Pointer {
        id: PointerId,
        kind: PointerKind,
        position: Point,
        modifiers: Modifiers,
    },
    Scroll {
        position: Point,
        delta: ScrollDelta,
        modifiers: Modifiers,
    },
    Key {
        code: KeyCode,
        pressed: bool,
        repeat: bool,
        modifiers: Modifiers,
        /// Committed printable text produced by this key event, if any.
        text: Option<String>,
    },
    /// Standalone committed text input (such as an IME commit) not bundled with a [`Self::Key`] event.
    Text(String),
    /// Active IME preedit string and optional UTF-8 byte cursor range `(start, end)`.
    ImePreedit {
        text: String,
        cursor: Option<(usize, usize)>,
    },
    /// Element-level keyboard focus acquired (`true`) or lost (`false`).
    Focus(bool),
}

/// Scoped capabilities available during [`crate::element::Element::event`].
///
/// Route geometry and hit paths remain frozen on the spatial projection settled prior to this
/// input turn. Focus, pointer-capture, and action effects take effect in causal call order once
/// the primary callback borrow exits; synthetic cleanup/hover callbacks (`Focus(false)`,
/// `PointerKind::Cancel`, `PointerKind::Leave`, `PointerKind::Enter`) defer follow-up focus/capture
/// requests to the next settlement wave and cannot re-acquire focus or capture for a retiring node.
pub struct EventDispatch<'a> {
    pub(crate) id: ElementId,
    pub(crate) window: WindowId,
    pub(crate) phase: EventPhase,
    pub(crate) local_position: Option<Point>,
    pub(crate) app: AppScope<'a>,
    pub(crate) dirty: DirtyFlags,
    pub(crate) content_offset_update: Option<Point>,
    pub(crate) effects: Vec<DispatchEffect>,
    pub(crate) _not_send_sync: PhantomData<*mut ()>,
}

impl EventDispatch<'_> {
    /// Returns the identity of the element currently handling the event.
    pub fn id(&self) -> ElementId {
        self.id
    }

    /// Returns the current dispatch phase (`Capture`, `Target`, or `Bubble`).
    pub fn phase(&self) -> EventPhase {
        self.phase
    }

    /// Returns the event position transformed into the current element's local coordinate space,
    /// if the event carries a window position.
    pub fn local_position(&self) -> Option<Point> {
        self.local_position
    }

    /// Borrows short-lived control over the current window.
    pub fn window(&mut self) -> WindowScope<'_> {
        self.app.window_unchecked(self.window)
    }

    /// Borrows short-lived control over application-level services and other windows.
    pub fn app(&mut self) -> AppScope<'_> {
        self.app.reborrow()
    }

    /// Requests keyboard focus for the current element.
    pub fn request_focus(&mut self) {
        self.effects.push(DispatchEffect::Focus(Some(self.id)));
    }

    /// Requests keyboard focus for `target` within the current window.
    pub fn request_focus_for(&mut self, target: ElementId) {
        self.effects.push(DispatchEffect::Focus(Some(target)));
    }

    /// Clears keyboard focus in the current window.
    pub fn clear_focus(&mut self) {
        self.effects.push(DispatchEffect::Focus(None));
    }

    /// Requests capture of `pointer` for the current element.
    pub fn capture_pointer(&mut self, pointer: PointerId) {
        self.effects.push(DispatchEffect::Capture(pointer, self.id));
    }

    /// Releases `pointer` capture if currently held by this element.
    pub fn release_pointer(&mut self, pointer: PointerId) {
        self.effects.push(DispatchEffect::Release(pointer, self.id));
    }

    /// Queues a typed [`Action`] payload to execute in causal FIFO order once event routing finishes.
    ///
    /// # Panics
    ///
    /// Panics if `action` belongs to a [`crate::view::View`] in a different window.
    pub fn trigger<D: 'static>(&mut self, action: &Action<D>, data: D) {
        assert_eq!(
            action.window, self.window,
            "EventDispatch::trigger: Action belongs to window {:?} and cannot be triggered from window {:?}",
            action.window, self.window,
        );
        self.effects.push(DispatchEffect::Trigger(QueuedAction {
            owner: action.owner,
            callback: Rc::clone(&action.callback),
            payload: Box::new(data),
        }));
    }

    /// Updates this element's child content translation for the next spatial projection pass.
    ///
    /// Does not mutate the frozen coordinates of the input event currently being routed.
    ///
    /// # Panics
    ///
    /// Panics if `offset` is non-finite.
    pub fn set_content_offset(&mut self, offset: Point) {
        assert!(
            offset.is_finite(),
            "EventDispatch::set_content_offset: offset must be finite, got {offset:?}"
        );
        self.content_offset_update = Some(offset);
    }

    pub fn mark_reconcile_dirty(&mut self) {
        self.dirty.insert(DirtyFlags::RECONCILE);
    }

    pub fn mark_layout_dirty(&mut self) {
        self.dirty.insert(DirtyFlags::LAYOUT);
    }

    pub fn mark_paint_dirty(&mut self) {
        self.dirty.insert(DirtyFlags::PAINT);
    }

    pub fn mark_hit_test_dirty(&mut self) {
        self.dirty.insert(DirtyFlags::HIT_TEST);
    }
}
