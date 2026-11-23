//! Allocation-free pointer button tracking, pointer capture, and hover transition state machine.

use crate::application::AppScope;
use crate::element::ElementId;
use crate::element::nodes::MountedNodes;
use crate::layout::Point;
use crate::layout::spatial::WindowLayout;
use crate::window::WindowId;

use super::routing::WindowInteraction;
use super::{InputEvent, Modifiers, PointerButton, PointerId, PointerKind};

/// Zero-allocation bitmask tracking currently depressed buttons on one pointer stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PressedButtons {
    standard_bits: u8,
    other_bits: u32,
    high_other_count: u16,
}

impl PressedButtons {
    fn standard_mask(button: PointerButton) -> Option<u8> {
        match button {
            PointerButton::Primary => Some(1 << 0),
            PointerButton::Secondary => Some(1 << 1),
            PointerButton::Middle => Some(1 << 2),
            PointerButton::Back => Some(1 << 3),
            PointerButton::Forward => Some(1 << 4),
            PointerButton::Other(_) => None,
        }
    }

    pub(crate) fn insert(&mut self, button: PointerButton) {
        if let Some(mask) = Self::standard_mask(button) {
            self.standard_bits |= mask;
        } else if let PointerButton::Other(code) = button {
            if code < 32 {
                self.other_bits |= 1_u32 << code;
            } else {
                self.high_other_count = self.high_other_count.saturating_add(1);
            }
        }
    }

    pub(crate) fn remove(&mut self, button: PointerButton) {
        if let Some(mask) = Self::standard_mask(button) {
            self.standard_bits &= !mask;
        } else if let PointerButton::Other(code) = button {
            if code < 32 {
                self.other_bits &= !(1_u32 << code);
            } else {
                self.high_other_count = self.high_other_count.saturating_sub(1);
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    pub(crate) fn is_empty(self) -> bool {
        self.standard_bits == 0 && self.other_bits == 0 && self.high_other_count == 0
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PointerRequest {
    Capture(PointerId, ElementId),
    Release(PointerId, ElementId),
}

pub(crate) struct PointerState {
    pub(crate) position: Point,
    pub(crate) modifiers: Modifiers,
    pub(crate) inside: bool,
    pub(crate) hovered: Option<ElementId>,
    pub(crate) captured: Option<ElementId>,
    pub(crate) pressed_buttons: PressedButtons,
    pub(crate) capture_requested_in_current_turn: bool,
}

impl PointerState {
    pub(crate) fn new(position: Point, modifiers: Modifiers, inside: bool) -> Self {
        Self {
            position,
            modifiers,
            inside,
            hovered: None,
            captured: None,
            pressed_buttons: PressedButtons::default(),
            capture_requested_in_current_turn: false,
        }
    }
}

/// Stack-inline snapshot of active `PointerId`s so single-mouse desktop turns never heap-allocate
/// a `Vec<PointerId>` when iterating pointers across callbacks.
pub(crate) enum PointerIdList {
    Inline { ids: [PointerId; 4], len: usize },
    Heap(Vec<PointerId>),
}

impl PointerIdList {
    pub(crate) fn from_iter(iter: impl ExactSizeIterator<Item = PointerId>) -> Self {
        let total = iter.len();
        if total <= 4 {
            let mut ids = [PointerId(0); 4];
            let mut len = 0;
            for id in iter {
                ids[len] = id;
                len += 1;
            }
            Self::Inline { ids, len }
        } else {
            Self::Heap(iter.collect())
        }
    }

    pub(crate) fn as_slice(&self) -> &[PointerId] {
        match self {
            Self::Inline { ids, len } => &ids[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl WindowInteraction {
    #[expect(
        clippy::too_many_arguments,
        reason = "pointer routing coordinates disjoint window, node, layout, and pointer fields"
    )]
    pub(crate) fn route_pointer(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        id: PointerId,
        kind: PointerKind,
        position: Point,
        modifiers: Modifiers,
    ) {
        let marks_inside = matches!(
            kind,
            PointerKind::Move | PointerKind::Enter | PointerKind::Down(_) | PointerKind::Up(_)
        );
        let has_qualified_capture = {
            let entry = self
                .pointers
                .entry(id)
                .or_insert_with(|| PointerState::new(position, modifiers, marks_inside));
            entry.position = position;
            entry.modifiers = modifiers;
            entry.capture_requested_in_current_turn = false;
            if marks_inside {
                entry.inside = true;
            } else if matches!(kind, PointerKind::Leave | PointerKind::Cancel) {
                entry.inside = false;
            }

            if let Some(cap) = entry.captured
                && !Self::is_qualified(nodes, layout, cap)
            {
                entry.captured = None;
            }

            match kind {
                PointerKind::Down(btn) => {
                    entry.pressed_buttons.insert(btn);
                }
                PointerKind::Up(btn) => {
                    entry.pressed_buttons.remove(btn);
                }
                PointerKind::Cancel => {
                    entry.pressed_buttons.clear();
                }
                PointerKind::Leave => {
                    if entry.captured.is_none() {
                        entry.pressed_buttons.clear();
                    }
                }
                PointerKind::Move | PointerKind::Enter => {}
            }

            entry.captured
        };

        match kind {
            PointerKind::Leave => {
                if has_qualified_capture.is_none() {
                    self.transition_hover(
                        window, nodes, layout, app, id, None, position, modifiers,
                    );
                }
            }
            PointerKind::Enter => {
                if has_qualified_capture.is_none() {
                    let hit = layout.hit_test(nodes, position);
                    self.transition_hover(window, nodes, layout, app, id, hit, position, modifiers);
                }
            }
            PointerKind::Cancel => {
                self.cancel_single_pointer(window, nodes, layout, app, id, position, modifiers);
            }
            PointerKind::Move | PointerKind::Down(_) | PointerKind::Up(_) => {
                let target = if let Some(captured) = has_qualified_capture {
                    Some(captured)
                } else {
                    let geometric_hit = layout.hit_test(nodes, position);
                    if matches!(kind, PointerKind::Move | PointerKind::Down(_)) {
                        self.transition_hover(
                            window,
                            nodes,
                            layout,
                            app.reborrow(),
                            id,
                            geometric_hit,
                            position,
                            modifiers,
                        );
                        if !app.is_window_admissible(window) {
                            return;
                        }
                    }
                    geometric_hit
                };

                if let Some(target) = target {
                    let ev = InputEvent::Pointer {
                        id,
                        kind,
                        position,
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

                if !app.is_window_admissible(window) {
                    return;
                }

                if matches!(kind, PointerKind::Up(_)) {
                    let auto_released = if let Some(p) = self.pointers.get_mut(&id)
                        && p.captured.is_some()
                        && p.pressed_buttons.is_empty()
                        && !p.capture_requested_in_current_turn
                    {
                        p.captured = None;
                        true
                    } else {
                        false
                    };

                    if auto_released {
                        self.sync_hover_after_capture_release(window, nodes, layout, app, id);
                    }
                }
            }
        }
    }

    pub(crate) fn sync_hover_after_capture_release(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        app: AppScope<'_>,
        pointer: PointerId,
    ) {
        if !app.is_window_admissible(window) {
            return;
        }
        let Some((inside, pos, mods)) = self.pointers.get_mut(&pointer).map(|p| {
            if !p.inside {
                p.pressed_buttons.clear();
            }
            (p.inside, p.position, p.modifiers)
        }) else {
            return;
        };
        let next_hover = inside.then(|| layout.hit_test(nodes, pos)).flatten();
        self.transition_hover(window, nodes, layout, app, pointer, next_hover, pos, mods);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "hover transition updates pointer state and dispatches Leave/Enter on target nodes"
    )]
    pub(crate) fn transition_hover(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        pointer: PointerId,
        next: Option<ElementId>,
        position: Point,
        modifiers: Modifiers,
    ) {
        let next = next.filter(|&id| Self::is_qualified(nodes, layout, id));
        let previous = match self.pointers.get_mut(&pointer) {
            Some(st) => {
                if st.hovered == next {
                    return;
                }
                st.hovered.take()
            }
            None => return,
        };

        if let Some(prev) = previous {
            let ev = InputEvent::Pointer {
                id: pointer,
                kind: PointerKind::Leave,
                position,
                modifiers,
            };
            self.dispatch_cleanup_target(
                window,
                nodes,
                layout,
                app.reborrow(),
                prev,
                &ev,
                Some(position),
            );
            if !app.is_window_admissible(window) {
                return;
            }
        }

        if let Some(target) = next
            && Self::is_qualified(nodes, layout, target)
        {
            if let Some(st) = self.pointers.get_mut(&pointer) {
                st.hovered = Some(target);
            }
            let ev = InputEvent::Pointer {
                id: pointer,
                kind: PointerKind::Enter,
                position,
                modifiers,
            };
            self.dispatch_synthetic_target(window, nodes, layout, app, target, &ev, Some(position));
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pointer cancellation updates pointer state and dispatches Cancel/Leave on target nodes"
    )]
    pub(crate) fn cancel_single_pointer(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        pointer: PointerId,
        position: Point,
        modifiers: Modifiers,
    ) {
        let Some((cap, hov)) = self.pointers.get_mut(&pointer).map(|st| {
            st.inside = false;
            st.pressed_buttons.clear();
            st.capture_requested_in_current_turn = false;
            (st.captured.take(), st.hovered.take())
        }) else {
            return;
        };

        if let Some(cap) = cap {
            let ev = InputEvent::Pointer {
                id: pointer,
                kind: PointerKind::Cancel,
                position,
                modifiers,
            };
            self.dispatch_cleanup_target(
                window,
                nodes,
                layout,
                app.reborrow(),
                cap,
                &ev,
                Some(position),
            );
        }
        if let Some(hov) = hov {
            let ev = InputEvent::Pointer {
                id: pointer,
                kind: PointerKind::Leave,
                position,
                modifiers,
            };
            self.dispatch_cleanup_target(window, nodes, layout, app, hov, &ev, Some(position));
        }
    }

    pub(crate) fn apply_pointer_request(
        &mut self,
        window: WindowId,
        nodes: &mut MountedNodes,
        layout: &mut WindowLayout,
        mut app: AppScope<'_>,
        request: PointerRequest,
    ) {
        if !app.is_window_admissible(window) {
            return;
        }

        match request {
            PointerRequest::Capture(pointer, target_id) => {
                if !Self::is_qualified(nodes, layout, target_id) {
                    return;
                }
                let prev_info = match self.pointers.get_mut(&pointer) {
                    Some(st) => {
                        st.capture_requested_in_current_turn = true;
                        if st.captured == Some(target_id) {
                            return;
                        }
                        let prev = st.captured.replace(target_id);
                        (prev, st.position, st.modifiers)
                    }
                    None => return,
                };
                if let (Some(prev), pos, mods) = prev_info {
                    let ev = InputEvent::Pointer {
                        id: pointer,
                        kind: PointerKind::Cancel,
                        position: pos,
                        modifiers: mods,
                    };
                    self.dispatch_cleanup_target(
                        window,
                        nodes,
                        layout,
                        app.reborrow(),
                        prev,
                        &ev,
                        Some(pos),
                    );
                }
            }
            PointerRequest::Release(pointer, owner_id) => {
                let released = if let Some(st) = self.pointers.get_mut(&pointer)
                    && st.captured == Some(owner_id)
                {
                    st.captured = None;
                    st.capture_requested_in_current_turn = false;
                    true
                } else {
                    false
                };

                if released {
                    self.sync_hover_after_capture_release(window, nodes, layout, app, pointer);
                }
            }
        }
    }
}
