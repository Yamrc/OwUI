//! Input routing, frozen-pose path dispatch, keyboard focus settlement, and causal action queue.

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::marker::PhantomData;
use std::rc::Rc;

use crate::application::AppScope;
use crate::element::ElementId;
use crate::element::nodes::MountedNodes;
use crate::element::payload::DirtyFlags;
use crate::identity::NodeSlotKey;
use crate::layout::Point;
use crate::layout::spatial::WindowLayout;
use crate::view::{ErasedActionFn, Rebuild, ViewScope};
use crate::window::WindowId;

use super::pointer::{PointerIdList, PointerRequest, PointerState};
use super::{EventDispatch, EventPhase, InputEvent, PointerId, PointerKind, Propagation};

pub(crate) struct QueuedAction {
    pub(crate) owner: ElementId,
    pub(crate) callback: Rc<ErasedActionFn>,
    pub(crate) payload: Box<dyn Any>,
}

pub(crate) enum DispatchEffect {
    Focus(Option<ElementId>),
    Capture(PointerId, ElementId),
    Release(PointerId, ElementId),
    Trigger(QueuedAction),
}

/// Stack-inline ancestor path snapshot `[root, ..., parent]` avoiding per-event heap allocation on
/// trees up to 32 levels deep while remaining reentrancy-safe across synthetic callbacks.
struct AncestorPath {
    inline: [(NodeSlotKey, Option<Point>); 32],
    len: usize,
    heap: Vec<(NodeSlotKey, Option<Point>)>,
}

impl AncestorPath {
    fn build(nodes: &MountedNodes, layout: &WindowLayout, target_slot: NodeSlotKey) -> Self {
        let mut inline = [(NodeSlotKey::default(), None); 32];
        let mut len = 0;
        let mut cursor = nodes.get(target_slot).and_then(|n| n.parent);

        while let Some(slot) = cursor {
            let origin = layout.pose(slot).map(|p| p.window_origin);
            if len < 32 {
                inline[len] = (slot, origin);
                len += 1;
                cursor = nodes.get(slot).and_then(|n| n.parent);
            } else {
                let mut vec = Vec::with_capacity(64);
                vec.extend_from_slice(&inline[..len]);
                vec.push((slot, origin));
                cursor = nodes.get(slot).and_then(|n| n.parent);
                while let Some(more_slot) = cursor {
                    vec.push((more_slot, layout.pose(more_slot).map(|p| p.window_origin)));
                    cursor = nodes.get(more_slot).and_then(|n| n.parent);
                }
                vec.reverse();
                return Self {
                    inline,
                    len: 0,
                    heap: vec,
                };
            }
        }

        inline[..len].reverse();
        Self {
            inline,
            len,
            heap: Vec::new(),
        }
    }

    fn as_slice(&self) -> &[(NodeSlotKey, Option<Point>)] {
        if self.heap.is_empty() {
            &self.inline[..self.len]
        } else {
            self.heap.as_slice()
        }
    }
}

/// Per-window keyboard focus, pointer capture, hover tracking, and queued actions.
#[derive(Default)]
pub(crate) struct WindowInteraction {
    window_focused: bool,
    focused_target: Option<ElementId>,
    /// `true` iff `focused_target == Some(id)`, `window_focused == true`, and `InputEvent::Focus(true)`
    /// has been delivered to `id` without a subsequent `InputEvent::Focus(false)`.
    focus_delivered: bool,
    pub(crate) pointers: HashMap<PointerId, PointerState>,
    pending_focus_requests: VecDeque<Option<ElementId>>,
    deferred_pointer_requests: VecDeque<PointerRequest>,
    pending_actions: VecDeque<QueuedAction>,
}

impl WindowInteraction {
    pub(crate) fn set_initial_window_focused(&mut self, focused: bool) {
        self.window_focused = focused;
    }

    pub(crate) fn has_pending_work(&self) -> bool {
        !self.pending_focus_requests.is_empty()
            || !self.deferred_pointer_requests.is_empty()
            || !self.pending_actions.is_empty()
    }

    pub(crate) fn is_qualified(nodes: &MountedNodes, layout: &WindowLayout, id: ElementId) -> bool {
        nodes.is_active(id) && layout.is_participating(id.slot)
    }

    fn active_keyboard_target(
        &self,
        nodes: &MountedNodes,
        layout: &WindowLayout,
    ) -> Option<ElementId> {
        self.focused_target.filter(|&id| {
            self.window_focused && self.focus_delivered && Self::is_qualified(nodes, layout, id)
        })
    }

    fn pointer_ids(&self) -> PointerIdList {
        PointerIdList::from_iter(self.pointers.keys().copied())
    }

    /// Validates tree ownership and appends focus requests collected during `mount`, `update`,
    /// `View` configuration, `Action`, or `post_update` to be settled once layout completes.
    pub(crate) fn queue_focus_requests(
        &mut self,
        window: WindowId,
        nodes: &MountedNodes,
        requests: impl IntoIterator<Item = Option<ElementId>>,
    ) {
        for request in requests {
            if let Some(target) = request {
                assert_eq!(
                    target.tree,
                    nodes.domain(),
                    "ElementId {target:?} belongs to a different window tree and cannot be focused in {window:?}",
                );
            }
            self.pending_focus_requests.push_back(request);
        }
    }

    /// Drains deferred pointer requests and queued `Action`s prior to reconciliation, leaving
    /// `pending_focus_requests` intact until post-layout qualification is settled.
    pub(crate) fn flush_pre_reconcile_deferred(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
    ) -> bool {
        if self.deferred_pointer_requests.is_empty() && self.pending_actions.is_empty() {
            return false;
        }

        while let Some(req) = self.deferred_pointer_requests.pop_front() {
            if !app.is_window_admissible(window) {
                self.deferred_pointer_requests.clear();
                self.pending_actions.clear();
                return false;
            }
            self.apply_pointer_request(window, nodes, layout, app.reborrow(), req);
        }

        self.drain_actions(window, nodes, layout, app)
    }

    /// Synchronizes OS window focus changes (`PlatformWindowEvent::Focused(bool)`).
    pub(crate) fn set_window_focused(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        focused: bool,
    ) {
        if self.window_focused == focused {
            return;
        }
        self.window_focused = focused;

        if !focused {
            if std::mem::replace(&mut self.focus_delivered, false)
                && let Some(target) = self.focused_target
            {
                self.dispatch_cleanup_target(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    target,
                    &InputEvent::Focus(false),
                    None,
                );
            }
            let pids = self.pointer_ids();
            for &pid in pids.as_slice() {
                if !app.is_window_admissible(window) {
                    break;
                }
                if let Some((pos, mods)) =
                    self.pointers.get(&pid).map(|p| (p.position, p.modifiers))
                {
                    self.cancel_single_pointer(
                        window,
                        nodes,
                        layout,
                        app.reborrow(),
                        pid,
                        pos,
                        mods,
                    );
                }
            }
        } else if let Some(target) = self.focused_target {
            if Self::is_qualified(nodes, layout, target) {
                if !self.focus_delivered {
                    self.focus_delivered = true;
                    self.dispatch_synthetic_target(
                        window,
                        nodes,
                        layout,
                        app.reborrow(),
                        target,
                        &InputEvent::Focus(true),
                        None,
                    );
                }
            } else {
                self.focused_target = None;
                self.focus_delivered = false;
            }
        }

        if app.is_window_admissible(window) {
            let _ = self.drain_actions(window, nodes, layout, app);
        }
    }

    /// Routes one normalized [`InputEvent`] against the currently settled spatial projection,
    /// freezing target poses for the duration of the primary dispatch path, then drains emitted
    /// [`crate::view::Action`]s.
    pub(crate) fn route_input(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        event: InputEvent,
    ) {
        if !app.is_window_admissible(window) {
            return;
        }

        match event {
            InputEvent::Focus(_) => {}
            InputEvent::Pointer {
                id,
                kind,
                position,
                modifiers,
            } => {
                if !position.is_finite() {
                    return;
                }
                self.route_pointer(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    id,
                    kind,
                    position,
                    modifiers,
                );
            }
            InputEvent::Scroll {
                position,
                delta,
                modifiers,
            } => {
                if !position.is_finite() {
                    return;
                }
                if let Some(target) = layout.hit_test(nodes, position) {
                    let ev = InputEvent::Scroll {
                        position,
                        delta,
                        modifiers,
                    };
                    self.dispatch_path(
                        window,
                        nodes,
                        layout,
                        app.reborrow(),
                        target,
                        &ev,
                        Some(position),
                    );
                }
            }
            InputEvent::Key {
                code,
                pressed,
                repeat,
                modifiers,
                text,
            } => {
                if let Some(target) = self.active_keyboard_target(nodes, layout) {
                    let ev = InputEvent::Key {
                        code,
                        pressed,
                        repeat,
                        modifiers,
                        text,
                    };
                    self.dispatch_path(window, nodes, layout, app.reborrow(), target, &ev, None);
                }
            }
            InputEvent::Text(text) => {
                if let Some(target) = self.active_keyboard_target(nodes, layout) {
                    let ev = InputEvent::Text(text);
                    self.dispatch_path(window, nodes, layout, app.reborrow(), target, &ev, None);
                }
            }
            InputEvent::ImePreedit { text, cursor } => {
                if let Some(target) = self.active_keyboard_target(nodes, layout) {
                    let ev = InputEvent::ImePreedit { text, cursor };
                    self.dispatch_path(window, nodes, layout, app.reborrow(), target, &ev, None);
                }
            }
        }

        if app.is_window_admissible(window) {
            let _ = self.drain_actions(window, nodes, layout, app);
        } else {
            self.pending_actions.clear();
        }
    }

    /// Revokes focus, capture, and hover on slots that were marked `NodePhase::Retired` prior to
    /// running `Element::unmount`.
    pub(crate) fn revoke_retired_targets(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
    ) {
        if let Some(focused) = self.focused_target
            && !nodes.is_active(focused)
        {
            self.focused_target = None;
            if std::mem::replace(&mut self.focus_delivered, false) {
                self.dispatch_cleanup_target(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    focused,
                    &InputEvent::Focus(false),
                    None,
                );
            }
        }

        let pointer_ids = self.pointer_ids();
        for &pid in pointer_ids.as_slice() {
            if !app.is_window_admissible(window) {
                return;
            }
            let (retired_cap, retired_hov, pos, mods) = {
                let st = self.pointers.get_mut(&pid).expect("pointer exists");
                let bad_cap = st.captured.filter(|&c| !nodes.is_active(c));
                if bad_cap.is_some() {
                    st.captured = None;
                    st.pressed_buttons.clear();
                }
                let bad_hov = st.hovered.filter(|&h| !nodes.is_active(h));
                if bad_hov.is_some() {
                    st.hovered = None;
                }
                (bad_cap, bad_hov, st.position, st.modifiers)
            };

            if let Some(cap) = retired_cap {
                let ev = InputEvent::Pointer {
                    id: pid,
                    kind: PointerKind::Cancel,
                    position: pos,
                    modifiers: mods,
                };
                self.dispatch_cleanup_target(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    cap,
                    &ev,
                    Some(pos),
                );
            }
            if !app.is_window_admissible(window) {
                return;
            }
            if let Some(hov) = retired_hov {
                let ev = InputEvent::Pointer {
                    id: pid,
                    kind: PointerKind::Leave,
                    position: pos,
                    modifiers: mods,
                };
                self.dispatch_cleanup_target(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    hov,
                    &ev,
                    Some(pos),
                );
            }
        }
    }

    /// Settles post-layout focus qualification, collapses queued focus requests into a single
    /// transition to the final qualified target, and optionally re-evaluates stationary hover.
    pub(crate) fn settle_post_layout(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        recheck_stationary_hover: bool,
    ) {
        if !app.is_window_admissible(window) {
            return;
        }

        if let Some(focused) = self.focused_target
            && !Self::is_qualified(nodes, layout, focused)
        {
            self.focused_target = None;
            if std::mem::replace(&mut self.focus_delivered, false) {
                self.dispatch_cleanup_target(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    focused,
                    &InputEvent::Focus(false),
                    None,
                );
                if !app.is_window_admissible(window) {
                    return;
                }
            }
        }

        if !self.pending_focus_requests.is_empty() {
            let mut chosen: Option<Option<ElementId>> = None;
            while let Some(req) = self.pending_focus_requests.pop_back() {
                let qualified = match req {
                    None => true,
                    Some(id) => Self::is_qualified(nodes, layout, id),
                };
                if qualified {
                    chosen = Some(req);
                    self.pending_focus_requests.clear();
                    break;
                }
            }
            if let Some(next_target) = chosen {
                self.transition_focus_to(window, nodes, layout, app.reborrow(), next_target);
                if !app.is_window_admissible(window) {
                    return;
                }
            }
        }

        if self.window_focused
            && !self.focus_delivered
            && let Some(target) = self.focused_target
            && Self::is_qualified(nodes, layout, target)
        {
            self.focus_delivered = true;
            self.dispatch_synthetic_target(
                window,
                nodes,
                layout,
                app.reborrow(),
                target,
                &InputEvent::Focus(true),
                None,
            );
            if !app.is_window_admissible(window) {
                return;
            }
        }

        let pointer_ids = self.pointer_ids();
        for &pid in pointer_ids.as_slice() {
            if !app.is_window_admissible(window) {
                return;
            }
            let (invalid_cap, invalid_hov, pos, mods) = {
                let st = self.pointers.get_mut(&pid).expect("pointer exists");
                let bad_cap = st
                    .captured
                    .filter(|&c| !Self::is_qualified(nodes, layout, c));
                if bad_cap.is_some() {
                    st.captured = None;
                    st.pressed_buttons.clear();
                }
                let bad_hov = st
                    .hovered
                    .filter(|&h| !Self::is_qualified(nodes, layout, h));
                if bad_hov.is_some() {
                    st.hovered = None;
                }
                (bad_cap, bad_hov, st.position, st.modifiers)
            };

            if let Some(cap) = invalid_cap {
                let ev = InputEvent::Pointer {
                    id: pid,
                    kind: PointerKind::Cancel,
                    position: pos,
                    modifiers: mods,
                };
                self.dispatch_cleanup_target(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    cap,
                    &ev,
                    Some(pos),
                );
                if !app.is_window_admissible(window) {
                    return;
                }
            }
            if let Some(hov) = invalid_hov {
                let ev = InputEvent::Pointer {
                    id: pid,
                    kind: PointerKind::Leave,
                    position: pos,
                    modifiers: mods,
                };
                self.dispatch_cleanup_target(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    hov,
                    &ev,
                    Some(pos),
                );
                if !app.is_window_admissible(window) {
                    return;
                }
            }
        }

        if recheck_stationary_hover {
            for &pid in pointer_ids.as_slice() {
                if !app.is_window_admissible(window) {
                    return;
                }
                let Some((inside, is_captured, pos, mods)) = self
                    .pointers
                    .get(&pid)
                    .map(|p| (p.inside, p.captured.is_some(), p.position, p.modifiers))
                else {
                    continue;
                };
                if !inside || is_captured {
                    continue;
                }
                let next_hover = layout.hit_test(nodes, pos);
                self.transition_hover(
                    window,
                    nodes,
                    layout,
                    app.reborrow(),
                    pid,
                    next_hover,
                    pos,
                    mods,
                );
            }
        }

        self.pointers
            .retain(|_, p| p.inside || p.hovered.is_some() || p.captured.is_some());
    }

    /// Delivers terminal `Focus(false)`, `PointerKind::Cancel`, and `PointerKind::Leave` to active
    /// targets prior to unmounting the window tree on window closure.
    pub(crate) fn cancel_all_for_close(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
    ) {
        self.window_focused = false;
        let active_focus = self
            .focused_target
            .take()
            .filter(|_| std::mem::replace(&mut self.focus_delivered, false));

        if let Some(focused) = active_focus {
            self.dispatch_cleanup_target(
                window,
                nodes,
                layout,
                app.reborrow(),
                focused,
                &InputEvent::Focus(false),
                None,
            );
        }

        let pids = self.pointer_ids();
        for &pid in pids.as_slice() {
            if let Some((pos, mods)) = self.pointers.get(&pid).map(|p| (p.position, p.modifiers)) {
                self.cancel_single_pointer(window, nodes, layout, app.reborrow(), pid, pos, mods);
            }
        }

        self.clear_all();
    }

    /// Dispatches a full `Capture -> Target -> Bubble` path with frozen node origins snapshot at
    /// route entry, aborting immediately if any handler closes the window or quits the session.
    #[expect(
        clippy::too_many_arguments,
        reason = "path dispatch borrows disjoint window, node, layout, and event parameters"
    )]
    pub(crate) fn dispatch_path(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        target: ElementId,
        event: &InputEvent,
        window_position: Option<Point>,
    ) {
        if target.tree != nodes.domain()
            || !nodes.is_slot_active(target.slot)
            || !app.is_window_admissible(window)
        {
            return;
        }

        let ancestors = AncestorPath::build(nodes, layout, target.slot);
        let target_origin = layout.pose(target.slot).map(|p| p.window_origin);

        for &(slot, origin) in ancestors.as_slice() {
            if !app.is_window_admissible(window) {
                return;
            }
            let local_pos = window_position
                .zip(origin)
                .map(|(wp, o)| Point::new(wp.x - o.x, wp.y - o.y));
            let prop = self.invoke_event_callback(
                window,
                nodes,
                layout,
                app.reborrow(),
                slot,
                EventPhase::Capture,
                event,
                local_pos,
                false,
                false,
            );
            if prop == Propagation::Stop || !app.is_window_admissible(window) {
                return;
            }
        }

        if !app.is_window_admissible(window) {
            return;
        }

        let target_local = window_position
            .zip(target_origin)
            .map(|(wp, o)| Point::new(wp.x - o.x, wp.y - o.y));
        let prop = self.invoke_event_callback(
            window,
            nodes,
            layout,
            app.reborrow(),
            target.slot,
            EventPhase::Target,
            event,
            target_local,
            false,
            false,
        );
        if prop == Propagation::Stop || !app.is_window_admissible(window) {
            return;
        }

        for &(slot, origin) in ancestors.as_slice().iter().rev() {
            if !app.is_window_admissible(window) {
                return;
            }
            let local_pos = window_position
                .zip(origin)
                .map(|(wp, o)| Point::new(wp.x - o.x, wp.y - o.y));
            let prop = self.invoke_event_callback(
                window,
                nodes,
                layout,
                app.reborrow(),
                slot,
                EventPhase::Bubble,
                event,
                local_pos,
                false,
                false,
            );
            if prop == Propagation::Stop || !app.is_window_admissible(window) {
                return;
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "synthetic target dispatch forwards window, node, layout, and target pose"
    )]
    pub(crate) fn dispatch_synthetic_target(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        app: AppScope<'_>,
        target: ElementId,
        event: &InputEvent,
        window_position: Option<Point>,
    ) {
        if target.tree != nodes.domain()
            || !nodes.is_slot_active(target.slot)
            || !app.is_window_admissible(window)
        {
            return;
        }
        let local_pos = window_position
            .zip(layout.pose(target.slot))
            .map(|(wp, pose)| pose.to_local(wp));
        let _ = self.invoke_event_callback(
            window,
            nodes,
            layout,
            app,
            target.slot,
            EventPhase::Target,
            event,
            local_pos,
            true,
            false,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "cleanup dispatch forwards window, node, layout, and target pose"
    )]
    pub(crate) fn dispatch_cleanup_target(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        app: AppScope<'_>,
        target: ElementId,
        event: &InputEvent,
        window_position: Option<Point>,
    ) {
        if target.tree != nodes.domain() {
            return;
        }
        let local_pos = window_position
            .zip(layout.pose(target.slot))
            .map(|(wp, pose)| pose.to_local(wp));
        let _ = self.invoke_event_callback(
            window,
            nodes,
            layout,
            app,
            target.slot,
            EventPhase::Target,
            event,
            local_pos,
            true,
            true,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "callback execution coordinates node lease, dirty flags, offsets, and ordered effects"
    )]
    fn invoke_event_callback(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        slot: NodeSlotKey,
        phase: EventPhase,
        event: &InputEvent,
        local_position: Option<Point>,
        is_synthetic: bool,
        allow_retired_cleanup: bool,
    ) -> Propagation {
        let payload = if allow_retired_cleanup {
            nodes.lease_slot_payload_for_cleanup(slot)
        } else {
            nodes.lease_slot_payload(slot)
        };
        let Some(mut payload) = payload else {
            return Propagation::Continue;
        };
        let id = nodes.id_for(slot);

        let (propagation, dirty, offset_update, effects) = {
            let mut dispatch = EventDispatch {
                id,
                window,
                phase,
                local_position,
                app: app.reborrow(),
                dirty: DirtyFlags::empty(),
                content_offset_update: None,
                effects: Vec::new(),
                _not_send_sync: PhantomData,
            };
            let prop = payload.event(event, &mut dispatch);
            (
                prop,
                dispatch.dirty,
                dispatch.content_offset_update,
                dispatch.effects,
            )
        };

        if dirty.contains(DirtyFlags::LAYOUT) {
            layout.invalidate_measure_chain(nodes, slot);
        }
        if let Some(offset) = offset_update {
            layout.set_content_offset(slot, offset);
        }
        nodes.restore_payload(slot, payload, dirty);

        if !app.is_window_admissible(window) {
            return propagation;
        }

        for effect in effects {
            if !app.is_window_admissible(window) {
                break;
            }
            match effect {
                DispatchEffect::Trigger(action) => {
                    self.pending_actions.push_back(action);
                }
                DispatchEffect::Focus(target) => {
                    if is_synthetic {
                        self.queue_focus_requests(window, nodes, [target]);
                    } else {
                        self.transition_focus_to(window, nodes, layout, app.reborrow(), target);
                    }
                }
                DispatchEffect::Capture(pointer, target_id) => {
                    let req = PointerRequest::Capture(pointer, target_id);
                    if is_synthetic {
                        self.deferred_pointer_requests.push_back(req);
                    } else {
                        self.apply_pointer_request(window, nodes, layout, app.reborrow(), req);
                    }
                }
                DispatchEffect::Release(pointer, owner_id) => {
                    let req = PointerRequest::Release(pointer, owner_id);
                    if is_synthetic {
                        self.deferred_pointer_requests.push_back(req);
                    } else {
                        self.apply_pointer_request(window, nodes, layout, app.reborrow(), req);
                    }
                }
            }
        }

        propagation
    }

    fn transition_focus_to(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        target: Option<ElementId>,
    ) {
        if !app.is_window_admissible(window) {
            return;
        }

        match target {
            Some(target_id) => {
                assert_eq!(
                    target_id.tree,
                    nodes.domain(),
                    "ElementId {target_id:?} belongs to a different window tree and cannot be focused in {window:?}",
                );
                if !Self::is_qualified(nodes, layout, target_id) {
                    return;
                }
                if self.focused_target == Some(target_id) {
                    if self.window_focused && !self.focus_delivered {
                        self.focus_delivered = true;
                        self.dispatch_synthetic_target(
                            window,
                            nodes,
                            layout,
                            app,
                            target_id,
                            &InputEvent::Focus(true),
                            None,
                        );
                    }
                    return;
                }

                let prev = self.focused_target.take();
                let was_delivered = std::mem::replace(&mut self.focus_delivered, false);
                if was_delivered && let Some(prev_id) = prev {
                    self.dispatch_cleanup_target(
                        window,
                        nodes,
                        layout,
                        app.reborrow(),
                        prev_id,
                        &InputEvent::Focus(false),
                        None,
                    );
                }

                if app.is_window_admissible(window) && Self::is_qualified(nodes, layout, target_id)
                {
                    self.focused_target = Some(target_id);
                    if self.window_focused {
                        self.focus_delivered = true;
                        self.dispatch_synthetic_target(
                            window,
                            nodes,
                            layout,
                            app,
                            target_id,
                            &InputEvent::Focus(true),
                            None,
                        );
                    }
                }
            }
            None => {
                let prev = self.focused_target.take();
                let was_delivered = std::mem::replace(&mut self.focus_delivered, false);
                if was_delivered && let Some(prev_id) = prev {
                    self.dispatch_cleanup_target(
                        window,
                        nodes,
                        layout,
                        app,
                        prev_id,
                        &InputEvent::Focus(false),
                        None,
                    );
                }
            }
        }
    }

    /// Drains currently queued `Action` invocations in causal FIFO order, aborting immediately if
    /// an executed action closes the window or quits the session.
    pub(crate) fn drain_actions(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
    ) -> bool {
        let mut any_rebuilt = false;
        let count = self.pending_actions.len();
        for _ in 0..count {
            if !app.is_window_admissible(window) {
                self.pending_actions.clear();
                break;
            }
            let Some(action) = self.pending_actions.pop_front() else {
                break;
            };
            let Some(mut payload) = nodes.lease_active_payload(action.owner) else {
                continue;
            };

            let mut focus_requests = Vec::new();
            let rebuild = {
                let scope =
                    ViewScope::<()>::new(action.owner, window, app.reborrow(), &mut focus_requests);
                (action.callback)(payload.state_any_mut(), scope, action.payload)
            };

            let extra_dirty = if rebuild == Rebuild::This {
                any_rebuilt = true;
                layout.invalidate_measure_chain(nodes, action.owner.slot);
                DirtyFlags::all()
            } else {
                DirtyFlags::empty()
            };
            nodes.restore_payload(action.owner.slot, payload, extra_dirty);

            if !focus_requests.is_empty() && app.is_window_admissible(window) {
                self.queue_focus_requests(window, nodes, focus_requests);
            }
        }
        any_rebuilt
    }

    pub(crate) fn clear_all(&mut self) {
        self.window_focused = false;
        self.focused_target = None;
        self.focus_delivered = false;
        self.pointers.clear();
        self.pending_focus_requests.clear();
        self.deferred_pointer_requests.clear();
        self.pending_actions.clear();
    }
}
