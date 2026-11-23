//! Unified element protocol, declaration normalization, identity keys, and child reconciliation.
//!
//! Built-in and downstream custom elements implement the same [`Element`] trait without
//! `ElementError` propagation across lifecycle methods. Contract violations (duplicate sibling
//! keys, foreign child handles, reentrant borrows, or non-finite layout geometry) fail-stop via
//! assertions rather than speculative partial rollback.

pub(crate) mod nodes;
pub(crate) mod payload;
pub(crate) mod reconcile;

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::Arc;

use crate::application::AppScope;
use crate::identity::{NodeSlotKey, TreeDomain};
use crate::input::{EventDispatch, InputEvent, Propagation, WindowInteraction};
use crate::layout::spatial::WindowLayout;
use crate::layout::{Constraints, LayoutPass, Point, Size};
use crate::scene::{Canvas, WindowPainter};
use crate::view::{View, ViewScope};
use crate::window::{WindowId, WindowScope};

use nodes::MountedNodes;
use payload::DirtyFlags;
use reconcile::{ClaimSet, SeenKeys};

/// Tree-scoped, generation-checked handle to a mounted element node.
///
/// Each window tree allocates a distinct tree domain, preventing identically numbered slots
/// from two windows in the same session from aliasing one another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElementId {
    pub(crate) tree: TreeDomain,
    pub(crate) slot: NodeSlotKey,
}

/// String representation for [`Key::Text`], storing `&'static str` literals without heap
/// allocation while hashing and comparing equal to owned [`String`] / [`Arc<str>`] values.
#[derive(Clone)]
pub struct TextKey(TextKeyRepr);

#[derive(Clone)]
enum TextKeyRepr {
    Static(&'static str),
    Shared(Arc<str>),
}

impl TextKey {
    pub fn as_str(&self) -> &str {
        match &self.0 {
            TextKeyRepr::Static(s) => s,
            TextKeyRepr::Shared(s) => s,
        }
    }
}

impl fmt::Debug for TextKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl PartialEq for TextKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for TextKey {}

impl Hash for TextKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

/// Sibling identity within one parent's direct child set.
///
/// Keyed children match only explicit keys; unkeyed children match only unkeyed slots in order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Index(u64),
    Text(TextKey),
}

impl From<u64> for Key {
    fn from(value: u64) -> Self {
        Self::Index(value)
    }
}

impl From<usize> for Key {
    fn from(value: usize) -> Self {
        Self::Index(value as u64)
    }
}

impl From<&'static str> for Key {
    fn from(value: &'static str) -> Self {
        Self::Text(TextKey(TextKeyRepr::Static(value)))
    }
}

impl From<String> for Key {
    fn from(value: String) -> Self {
        Self::Text(TextKey(TextKeyRepr::Shared(Arc::from(value))))
    }
}

impl From<Arc<str>> for Key {
    fn from(value: Arc<str>) -> Self {
        Self::Text(TextKey(TextKeyRepr::Shared(value)))
    }
}

impl From<Cow<'static, str>> for Key {
    fn from(value: Cow<'static, str>) -> Self {
        match value {
            Cow::Borrowed(s) => Self::from(s),
            Cow::Owned(s) => Self::from(s),
        }
    }
}

/// Normalized declaration pairing an optional sibling [`Key`] with a concrete [`Element`].
pub struct ElementDescriptor<E: Element> {
    pub key: Option<Key>,
    pub element: E,
}

/// Conversion into a normalized [`ElementDescriptor`].
pub trait IntoElement: Sized {
    type Element: Element;

    fn into_element(self) -> ElementDescriptor<Self::Element>;
}

impl<E: Element> IntoElement for E {
    type Element = E;

    fn into_element(self) -> ElementDescriptor<Self::Element> {
        ElementDescriptor {
            key: None,
            element: self,
        }
    }
}

/// Attaches a sibling reconciliation [`Key`] without introducing an extra wrapper node in the tree.
pub struct Keyed<I: IntoElement> {
    key: Key,
    inner: I,
}

impl<I: IntoElement> IntoElement for Keyed<I> {
    type Element = I::Element;

    fn into_element(self) -> ElementDescriptor<Self::Element> {
        let mut descriptor = self.inner.into_element();
        descriptor.key = Some(self.key);
        descriptor
    }
}

/// Ergonomic declaration helpers available on every [`IntoElement`].
pub trait ElementExt: IntoElement {
    /// Assigns or overrides the sibling reconciliation key for this declaration.
    fn key(self, key: impl Into<Key>) -> Keyed<Self> {
        Keyed {
            key: key.into(),
            inner: self,
        }
    }
}

impl<I: IntoElement> ElementExt for I {}

/// Core lifecycle, layout, hit-testing, input, and painting protocol shared by all elements.
///
/// Stages here represent the Stage 1 provisional engine pipeline before Stage 2 finalizes
/// higher-level styling and built-in widget ergonomics.
pub trait Element: Sized + 'static {
    /// Persistent runtime state retained across compatible updates of the same mounted identity.
    type State: 'static;

    /// Initializes persistent state when a new node slot is mounted.
    fn mount(&mut self, scope: &mut MountScope) -> Self::State;

    /// Compares a compatible replacement element against `previous` while retaining `state`.
    ///
    /// After `update` returns, `self` replaces `previous` in the node slot. The default
    /// implementation conservatively marks reconciliation, layout, paint, and hit-test state dirty.
    fn update(&mut self, state: &mut Self::State, previous: &Self, scope: &mut UpdateScope) {
        let _ = (state, previous);
        scope.mark_reconcile_dirty();
        scope.mark_layout_dirty();
        scope.mark_paint_dirty();
        scope.mark_hit_test_dirty();
    }

    /// Declares or retains the complete ordered set of direct children.
    fn reconcile(&mut self, state: &mut Self::State, children: &mut ChildReconciler) {
        let _ = (state, children);
    }

    /// Measures and places direct children within `constraints` and returns this element's finite size.
    ///
    /// # Panics
    ///
    /// Returning non-finite, negative, or out-of-constraint dimensions triggers an engine assertion.
    fn layout(
        &mut self,
        state: &mut Self::State,
        pass: &mut LayoutPass,
        constraints: Constraints,
    ) -> Size;

    /// Tests whether `local_point` hits this element's own interactive body after descendant testing.
    ///
    /// Containers and [`crate::view::View`] boundaries default to `false` (pointer pass-through).
    fn hit_test(&self, state: &Self::State, size: Size, local_point: Point) -> bool {
        let _ = (state, size, local_point);
        false
    }

    /// Handles an input event during capture, target, or bubble dispatch.
    fn event(
        &self,
        state: &mut Self::State,
        event: &InputEvent,
        dispatch: &mut EventDispatch,
    ) -> Propagation {
        let _ = (state, event, dispatch);
        Propagation::Continue
    }

    /// Records element-local primitives drawn behind direct children.
    fn paint(&self, state: &Self::State, canvas: &mut Canvas, size: Size) {
        let _ = (state, canvas, size);
    }

    /// Records element-local primitives drawn in front of direct children.
    ///
    /// Foreground primitives do not intercept pointer hit-testing ahead of children.
    fn paint_foreground(&self, state: &Self::State, canvas: &mut Canvas, size: Size) {
        let _ = (state, canvas, size);
    }

    /// Releases resources in post-order (children before parent) before the node slot is reclaimed.
    fn unmount(&mut self, state: &mut Self::State, scope: &mut UnmountScope) {
        let _ = (state, scope);
    }
}

/// Scoped capabilities during [`Element::mount`].
pub struct MountScope<'a> {
    id: ElementId,
    window: WindowId,
    app: AppScope<'a>,
    focus_requests: &'a mut Vec<Option<ElementId>>,
}

impl<'a> MountScope<'a> {
    pub(crate) fn new(
        id: ElementId,
        window: WindowId,
        app: AppScope<'a>,
        focus_requests: &'a mut Vec<Option<ElementId>>,
    ) -> Self {
        Self {
            id,
            window,
            app,
            focus_requests,
        }
    }

    pub fn id(&self) -> ElementId {
        self.id
    }

    pub fn window(&mut self) -> WindowScope<'_> {
        self.app.window_unchecked(self.window)
    }

    pub fn app(&mut self) -> AppScope<'_> {
        self.app.reborrow()
    }

    /// Requests keyboard focus for this element once the current settlement layout completes.
    pub fn request_focus(&mut self) {
        self.focus_requests.push(Some(self.id));
    }

    /// Requests keyboard focus for `target` within the current window once layout completes.
    pub fn request_focus_for(&mut self, target: ElementId) {
        self.focus_requests.push(Some(target));
    }

    /// Clears keyboard focus in the current window once layout completes.
    pub fn clear_focus(&mut self) {
        self.focus_requests.push(None);
    }

    pub(crate) fn view_scope<V: View>(&mut self) -> ViewScope<'_, V> {
        ViewScope::new(
            self.id,
            self.window,
            self.app.reborrow(),
            &mut *self.focus_requests,
        )
    }
}

/// Scoped invalidation and window/application capabilities during [`Element::update`].
pub struct UpdateScope<'a> {
    id: ElementId,
    window: WindowId,
    app: AppScope<'a>,
    dirty: &'a mut DirtyFlags,
    focus_requests: &'a mut Vec<Option<ElementId>>,
}

impl<'a> UpdateScope<'a> {
    pub(crate) fn new(
        id: ElementId,
        window: WindowId,
        app: AppScope<'a>,
        dirty: &'a mut DirtyFlags,
        focus_requests: &'a mut Vec<Option<ElementId>>,
    ) -> Self {
        Self {
            id,
            window,
            app,
            dirty,
            focus_requests,
        }
    }

    pub fn id(&self) -> ElementId {
        self.id
    }

    pub fn window(&mut self) -> WindowScope<'_> {
        self.app.window_unchecked(self.window)
    }

    pub fn app(&mut self) -> AppScope<'_> {
        self.app.reborrow()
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

    /// Requests keyboard focus for this element once the current settlement layout completes.
    pub fn request_focus(&mut self) {
        self.focus_requests.push(Some(self.id));
    }

    /// Requests keyboard focus for `target` within the current window once layout completes.
    pub fn request_focus_for(&mut self, target: ElementId) {
        self.focus_requests.push(Some(target));
    }

    /// Clears keyboard focus in the current window once layout completes.
    pub fn clear_focus(&mut self) {
        self.focus_requests.push(None);
    }

    pub(crate) fn view_scope<V: View>(&mut self) -> ViewScope<'_, V> {
        ViewScope::new(
            self.id,
            self.window,
            self.app.reborrow(),
            &mut *self.focus_requests,
        )
    }
}

/// Scoped capabilities during [`Element::unmount`].
pub struct UnmountScope<'a> {
    id: ElementId,
    window: WindowId,
    app: AppScope<'a>,
}

impl<'a> UnmountScope<'a> {
    pub(crate) fn new(id: ElementId, window: WindowId, app: AppScope<'a>) -> Self {
        Self { id, window, app }
    }

    pub fn id(&self) -> ElementId {
        self.id
    }

    pub fn window(&mut self) -> WindowScope<'_> {
        self.app.window_unchecked(self.window)
    }

    pub fn app(&mut self) -> AppScope<'_> {
        self.app.reborrow()
    }
}

/// Complete direct-child reconciliation scope supplied to [`Element::reconcile`].
///
/// Previous direct children omitted when `reconcile` finishes are retired at the turn boundary.
pub struct ChildReconciler<'a> {
    pub(crate) parent_id: ElementId,
    pub(crate) window: WindowId,
    pub(crate) nodes: &'a mut MountedNodes,
    pub(crate) layout: &'a mut WindowLayout,
    pub(crate) interaction: &'a mut WindowInteraction,
    pub(crate) painter: &'a mut WindowPainter,
    pub(crate) app: AppScope<'a>,
    pub(crate) focus_requests: &'a mut Vec<Option<ElementId>>,
    pub(crate) old_children: Vec<NodeSlotKey>,
    pub(crate) claimed: ClaimSet,
    pub(crate) old_keyed: Option<HashMap<Key, usize>>,
    pub(crate) next_unkeyed_cursor: usize,
    pub(crate) seen_keys: SeenKeys,
    pub(crate) new_children: Vec<NodeSlotKey>,
    pub(crate) retired_during_pass: bool,
    pub(crate) _not_send_sync: PhantomData<*mut ()>,
}
