//! Direct-child reconciliation, strict keyed vs unkeyed isolation, and top-down dirty pass.

use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;

use crate::application::AppScope;
use crate::identity::NodeSlotKey;
use crate::input::WindowInteraction;
use crate::layout::spatial::WindowLayout;
use crate::scene::WindowPainter;
use crate::window::WindowId;

use super::nodes::MountedNodes;
use super::payload::{DirtyFlags, NodePhase, PayloadEntry};
use super::{
    ChildReconciler, Element, ElementDescriptor, ElementId, IntoElement, Key, UpdateScope,
};

const SMALL_KEY_SCAN_LIMIT: usize = 8;

pub(crate) enum ClaimSet {
    Inline(u64),
    Heap(Vec<bool>),
}

impl ClaimSet {
    fn new(len: usize) -> Self {
        if len < u64::BITS as usize {
            Self::Inline(0)
        } else {
            Self::Heap(vec![false; len])
        }
    }

    fn is_claimed(&self, index: usize) -> bool {
        match self {
            Self::Inline(bits) => (bits & (1_u64 << index)) != 0,
            Self::Heap(vec) => vec[index],
        }
    }

    fn claim(&mut self, index: usize) -> bool {
        match self {
            Self::Inline(bits) => {
                let mask = 1_u64 << index;
                let was_unclaimed = (*bits & mask) == 0;
                *bits |= mask;
                was_unclaimed
            }
            Self::Heap(vec) => !std::mem::replace(&mut vec[index], true),
        }
    }
}

#[derive(Default)]
pub(crate) enum SeenKeys {
    #[default]
    Empty,
    Small(Vec<Key>),
    Large(HashSet<Key>),
}

impl SeenKeys {
    fn insert(&mut self, key: Key) -> bool {
        match self {
            Self::Empty => {
                *self = Self::Small(vec![key]);
                true
            }
            Self::Small(vec) => {
                if vec.contains(&key) {
                    return false;
                }
                if vec.len() < SMALL_KEY_SCAN_LIMIT {
                    vec.push(key);
                    true
                } else {
                    let mut set: HashSet<Key> = HashSet::with_capacity(SMALL_KEY_SCAN_LIMIT * 2);
                    set.extend(vec.drain(..));
                    let inserted = set.insert(key);
                    *self = Self::Large(set);
                    inserted
                }
            }
            Self::Large(set) => set.insert(key),
        }
    }
}

impl<'a> ChildReconciler<'a> {
    #[expect(
        clippy::too_many_arguments,
        reason = "reconciliation borrows disjoint node, layout, interaction, and painter subsystems"
    )]
    pub(crate) fn new(
        parent_id: ElementId,
        window: WindowId,
        nodes: &'a mut MountedNodes,
        layout: &'a mut WindowLayout,
        interaction: &'a mut WindowInteraction,
        painter: &'a mut WindowPainter,
        app: AppScope<'a>,
        focus_requests: &'a mut Vec<Option<ElementId>>,
    ) -> Self {
        let old_children = std::mem::take(
            &mut nodes
                .get_mut(parent_id.slot)
                .expect("reconciling parent exists")
                .children,
        );
        let len = old_children.len();

        Self {
            parent_id,
            window,
            nodes,
            layout,
            interaction,
            painter,
            app,
            focus_requests,
            old_children,
            claimed: ClaimSet::new(len),
            old_keyed: None,
            next_unkeyed_cursor: 0,
            seen_keys: SeenKeys::Empty,
            new_children: Vec::with_capacity(len),
            retired_during_pass: false,
            _not_send_sync: PhantomData,
        }
    }

    pub(crate) fn window_id(&self) -> WindowId {
        self.window
    }

    /// Returns the identity of the parent element currently reconciling its direct children.
    pub fn parent_id(&self) -> ElementId {
        self.parent_id
    }

    /// Reconciles or mounts one direct child in declaration order and returns its [`ElementId`].
    ///
    /// # Panics
    ///
    /// Panics if an explicit [`Key`] duplicates another sibling in the same `reconcile` pass.
    pub fn push(&mut self, child: impl IntoElement) -> ElementId {
        self.push_inner(child)
    }

    /// Retains an existing direct child without supplying a replacement declaration.
    ///
    /// # Panics
    ///
    /// Panics if `existing_child` is not a live direct child of this parent or was already
    /// kept/pushed in the current `reconcile` pass.
    pub fn keep(&mut self, existing_child: ElementId) {
        let old_idx = (existing_child.tree == self.nodes.domain()
            && self.nodes.is_slot_active(existing_child.slot))
        .then(|| {
            self.old_children
                .iter()
                .position(|&slot| slot == existing_child.slot)
        })
        .flatten();

        let Some(idx) = old_idx else {
            panic!(
                "ChildReconciler::keep({existing_child:?}): handle is not a live direct child of parent {:?}",
                self.parent_id
            );
        };

        assert!(
            self.claimed.claim(idx),
            "ChildReconciler::keep({existing_child:?}): child was already retained or pushed in this reconcile pass"
        );

        if let Some(key) = self
            .nodes
            .get(existing_child.slot)
            .and_then(|record| record.sibling_key.clone())
        {
            assert!(
                self.seen_keys.insert(key.clone()),
                "ChildReconciler::keep({existing_child:?}): duplicate sibling Key {key:?} under parent {:?}",
                self.parent_id
            );
        }

        self.new_children.push(existing_child.slot);
    }

    fn find_matching_old(&mut self, key: Option<&Key>) -> Option<(usize, NodeSlotKey)> {
        match key {
            Some(target_key) => {
                if self.old_children.len() <= SMALL_KEY_SCAN_LIMIT {
                    for (idx, &slot) in self.old_children.iter().enumerate() {
                        if self.claimed.is_claimed(idx) {
                            continue;
                        }
                        if self
                            .nodes
                            .get(slot)
                            .and_then(|record| record.sibling_key.as_ref())
                            == Some(target_key)
                        {
                            return Some((idx, slot));
                        }
                    }
                    None
                } else {
                    let old_children = &self.old_children;
                    let nodes = &*self.nodes;
                    let map = self.old_keyed.get_or_insert_with(|| {
                        let mut index = HashMap::with_capacity(old_children.len());
                        for (idx, &slot) in old_children.iter().enumerate() {
                            if let Some(k) = nodes.get(slot).and_then(|r| r.sibling_key.clone()) {
                                index.insert(k, idx);
                            }
                        }
                        index
                    });
                    let &idx = map.get(target_key)?;
                    (!self.claimed.is_claimed(idx)).then_some((idx, self.old_children[idx]))
                }
            }
            None => {
                while self.next_unkeyed_cursor < self.old_children.len() {
                    let idx = self.next_unkeyed_cursor;
                    self.next_unkeyed_cursor += 1;
                    if self.claimed.is_claimed(idx) {
                        continue;
                    }
                    let slot = self.old_children[idx];
                    let is_unkeyed = self
                        .nodes
                        .get(slot)
                        .is_some_and(|record| record.sibling_key.is_none());
                    if is_unkeyed {
                        return Some((idx, slot));
                    }
                }
                None
            }
        }
    }

    fn retire_old_slot_immediately(&mut self, old_idx: usize, old_slot: NodeSlotKey) {
        let _ = self.claimed.claim(old_idx);
        self.nodes.mark_subtree_retired(old_slot);
        self.retired_during_pass = true;
        flush_retired_subtrees(
            self.window,
            self.nodes,
            self.layout,
            self.interaction,
            self.painter,
            self.app.reborrow(),
        );
    }

    fn push_inner<I: IntoElement>(&mut self, child: I) -> ElementId {
        let ElementDescriptor { key, mut element } = child.into_element();

        if let Some(ref k) = key {
            assert!(
                self.seen_keys.insert(k.clone()),
                "duplicate sibling Key {k:?} under parent {:?}",
                self.parent_id
            );
        }

        if let Some((old_idx, old_slot)) = self.find_matching_old(key.as_ref()) {
            let compatible = self
                .nodes
                .get(old_slot)
                .and_then(|record| record.payload.as_ref())
                .is_some_and(|payload| payload.element_type_id() == TypeId::of::<I::Element>());

            if compatible {
                let _ = self.claimed.claim(old_idx);
                let child_id = self.nodes.id_for(old_slot);

                if self.app.is_window_admissible(self.window) {
                    let mut payload = self
                        .nodes
                        .lease_slot_payload(old_slot)
                        .expect("matched old child must be active and not reentrantly leased");

                    let mut dirty = DirtyFlags::empty();
                    {
                        let entry = payload
                            .as_any_mut()
                            .downcast_mut::<PayloadEntry<I::Element>>()
                            .expect("TypeId-verified PayloadEntry preserves concrete type");
                        let mut scope = UpdateScope::new(
                            child_id,
                            self.window,
                            self.app.reborrow(),
                            &mut dirty,
                            &mut *self.focus_requests,
                        );
                        element.update(&mut entry.state, &entry.element, &mut scope);
                        entry.element = element;
                    }

                    if dirty.contains(DirtyFlags::LAYOUT) {
                        self.layout.invalidate_measure_chain(self.nodes, old_slot);
                    }
                    self.nodes.restore_payload(old_slot, payload, dirty);
                }

                self.new_children.push(old_slot);
                return child_id;
            }

            // Incompatible concrete type at the matched slot: retire and unmount the old subtree
            // before mounting the replacement so exclusive window resources released in `unmount`
            // never clobber `mount` initialization on the replacement node.
            self.retire_old_slot_immediately(old_idx, old_slot);
        }

        let new_id = self.nodes.mount_child(
            self.parent_id.slot,
            key,
            element,
            self.window,
            self.app.reborrow(),
            &mut *self.focus_requests,
        );
        self.layout
            .invalidate_measure_chain(self.nodes, new_id.slot);
        self.new_children.push(new_id.slot);
        new_id
    }

    pub(crate) fn finish(self) {
        let order_or_membership_changed =
            self.retired_during_pass || self.old_children != self.new_children;

        if let Some(parent_record) = self.nodes.get_mut(self.parent_id.slot) {
            parent_record.children = self.new_children;
        }

        let mut marked_tail_retired = false;
        for (idx, old_slot) in self.old_children.into_iter().enumerate() {
            if !self.claimed.is_claimed(idx) {
                self.nodes.mark_subtree_retired(old_slot);
                marked_tail_retired = true;
            }
        }

        if marked_tail_retired && self.app.is_window_admissible(self.window) {
            flush_retired_subtrees(
                self.window,
                self.nodes,
                self.layout,
                self.interaction,
                self.painter,
                self.app,
            );
        }

        if order_or_membership_changed {
            self.nodes
                .mark_dirty(self.parent_id.slot, DirtyFlags::LAYOUT);
            self.layout
                .invalidate_measure_chain(self.nodes, self.parent_id.slot);
            self.nodes.note_topology_changed();
        }
    }
}

/// Revokes active focus/capture/hover referencing any slot marked `NodePhase::Retired`, then
/// unmounts retired subtrees in post-order and purges companion layout/paint records.
pub(crate) fn flush_retired_subtrees(
    window: WindowId,
    nodes: &mut MountedNodes,
    layout: &mut WindowLayout,
    interaction: &mut WindowInteraction,
    painter: &mut WindowPainter,
    mut app: AppScope<'_>,
) -> bool {
    if !nodes.has_pending_retired() {
        return false;
    }

    if app.is_window_admissible(window) {
        interaction.revoke_retired_targets(window, nodes, layout, app.reborrow());
    }

    if !app.is_window_admissible(window) {
        return false;
    }

    nodes.drain_retired(window, app, |slot| {
        layout.remove_slot(slot);
        painter.remove_slot(slot);
    })
}

/// Runs top-down reconciliation until all dirty active nodes (including newly mounted descendants)
/// have sealed their direct child sets, aborting immediately if the window transitions to `Closing`.
pub(crate) fn reconcile_dirty_subtrees(
    window: WindowId,
    nodes: &mut MountedNodes,
    layout: &mut WindowLayout,
    interaction: &mut WindowInteraction,
    painter: &mut WindowPainter,
    mut app: AppScope<'_>,
    focus_requests: &mut Vec<Option<ElementId>>,
) {
    while nodes.has_pending_reconcile() && app.is_window_admissible(window) {
        let batch = nodes.take_reconcile_batch();
        if batch.is_empty() {
            break;
        }
        for slot in batch {
            if !app.is_window_admissible(window) {
                return;
            }
            let should_run = nodes.get(slot).is_some_and(|node| {
                node.phase == NodePhase::Active && node.dirty.contains(DirtyFlags::RECONCILE)
            });
            if !should_run {
                continue;
            }
            if let Some(node) = nodes.get_mut(slot) {
                node.dirty.remove(DirtyFlags::RECONCILE);
            }

            let parent_id = nodes.id_for(slot);
            let Some(mut payload) = nodes.lease_slot_payload(slot) else {
                continue;
            };

            {
                let mut reconciler = ChildReconciler::new(
                    parent_id,
                    window,
                    nodes,
                    layout,
                    interaction,
                    painter,
                    app.reborrow(),
                    focus_requests,
                );
                payload.reconcile(&mut reconciler);
                reconciler.finish();
            }

            nodes.restore_payload(slot, payload, DirtyFlags::empty());
        }
    }
}
