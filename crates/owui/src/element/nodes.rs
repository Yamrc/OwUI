//! Mounted node slot arena, parent-child topology links, dirty queues, and post-order retirement.
//!
//! Node topology (`MountedNodes`) stays physically disjoint from `WindowLayout`, `WindowInteraction`,
//! and `WindowPainter` so active callbacks can borrow across subsystems without `RefCell` or `unsafe`.

use slotmap::SlotMap;

use crate::application::AppScope;
use crate::identity::{NodeSlotKey, TreeDomain};
use crate::window::WindowId;

use super::payload::{DirtyFlags, MountedPayload, NodePhase, PayloadEntry};
use super::{Element, ElementId, Key, MountScope, UnmountScope};

pub(crate) struct NodeRecord {
    pub(crate) phase: NodePhase,
    pub(crate) parent: Option<NodeSlotKey>,
    pub(crate) depth: u32,
    pub(crate) sibling_key: Option<Key>,
    pub(crate) children: Vec<NodeSlotKey>,
    pub(crate) dirty: DirtyFlags,
    pub(crate) payload: Option<Box<dyn MountedPayload>>,
}

/// Contiguous slot arena of mounted element records and invalidation queues for one window.
pub(crate) struct MountedNodes {
    domain: TreeDomain,
    slots: SlotMap<NodeSlotKey, NodeRecord>,
    root: Option<NodeSlotKey>,
    reconcile_queue: Vec<NodeSlotKey>,
    paint_queue: Vec<NodeSlotKey>,
    retired_roots: Vec<NodeSlotKey>,
    layout_dirty: bool,
    hit_test_dirty: bool,
    topology_changed: bool,
}

impl MountedNodes {
    /// Allocates a new tree domain and mounts `element` as the root node.
    pub(crate) fn mount_root<E: Element>(
        window: WindowId,
        mut element: E,
        mut app: AppScope<'_>,
        focus_requests: &mut Vec<Option<ElementId>>,
    ) -> Self {
        let domain = TreeDomain::allocate();
        let mut slots = SlotMap::with_key();
        let root_slot = slots.insert(NodeRecord {
            phase: NodePhase::Mounting,
            parent: None,
            depth: 0,
            sibling_key: None,
            children: Vec::new(),
            dirty: DirtyFlags::empty(),
            payload: None,
        });
        let root_id = ElementId {
            tree: domain,
            slot: root_slot,
        };
        let state = {
            let mut scope = MountScope::new(root_id, window, app.reborrow(), focus_requests);
            element.mount(&mut scope)
        };

        let record = slots
            .get_mut(root_slot)
            .expect("root slot remains allocated across mount");
        record.phase = NodePhase::Active;
        record.payload = Some(Box::new(PayloadEntry { element, state }));

        let mut nodes = Self {
            domain,
            slots,
            root: Some(root_slot),
            reconcile_queue: Vec::new(),
            paint_queue: Vec::new(),
            retired_roots: Vec::new(),
            layout_dirty: true,
            hit_test_dirty: true,
            topology_changed: true,
        };
        nodes.mark_dirty(root_slot, DirtyFlags::all());
        nodes
    }

    /// Mounts a newly created child node under `parent_slot`.
    ///
    /// If the hosting window transitioned to `Closing` or the session started exiting earlier in
    /// the same parent callback, returns an inert retired slot without invoking `Element::mount`.
    pub(crate) fn mount_child<E: Element>(
        &mut self,
        parent_slot: NodeSlotKey,
        sibling_key: Option<Key>,
        mut element: E,
        window: WindowId,
        mut app: AppScope<'_>,
        focus_requests: &mut Vec<Option<ElementId>>,
    ) -> ElementId {
        let depth = self
            .slots
            .get(parent_slot)
            .expect("parent slot exists during child mount")
            .depth
            .checked_add(1)
            .expect("element tree depth overflow");

        if !app.is_window_admissible(window) {
            let slot = self.slots.insert(NodeRecord {
                phase: NodePhase::Retired,
                parent: None,
                depth,
                sibling_key,
                children: Vec::new(),
                dirty: DirtyFlags::empty(),
                payload: None,
            });
            self.retired_roots.push(slot);
            return ElementId {
                tree: self.domain,
                slot,
            };
        }

        let slot = self.slots.insert(NodeRecord {
            phase: NodePhase::Mounting,
            parent: Some(parent_slot),
            depth,
            sibling_key,
            children: Vec::new(),
            dirty: DirtyFlags::empty(),
            payload: None,
        });
        let id = ElementId {
            tree: self.domain,
            slot,
        };
        let state = {
            let mut scope = MountScope::new(id, window, app.reborrow(), focus_requests);
            element.mount(&mut scope)
        };

        let record = self
            .slots
            .get_mut(slot)
            .expect("newly mounted child slot remains allocated");
        record.phase = NodePhase::Active;
        record.payload = Some(Box::new(PayloadEntry { element, state }));

        self.mark_dirty(slot, DirtyFlags::all());
        self.topology_changed = true;
        id
    }

    pub(crate) fn domain(&self) -> TreeDomain {
        self.domain
    }

    pub(crate) fn id_for(&self, slot: NodeSlotKey) -> ElementId {
        ElementId {
            tree: self.domain,
            slot,
        }
    }

    pub(crate) fn root_slot(&self) -> Option<NodeSlotKey> {
        self.root
    }

    pub(crate) fn is_active(&self, id: ElementId) -> bool {
        id.tree == self.domain && self.is_slot_active(id.slot)
    }

    pub(crate) fn is_slot_active(&self, slot: NodeSlotKey) -> bool {
        self.slots
            .get(slot)
            .is_some_and(|node| node.phase == NodePhase::Active)
    }

    pub(crate) fn get(&self, slot: NodeSlotKey) -> Option<&NodeRecord> {
        self.slots.get(slot)
    }

    pub(crate) fn get_mut(&mut self, slot: NodeSlotKey) -> Option<&mut NodeRecord> {
        self.slots.get_mut(slot)
    }

    /// Marks `flags` on `slot` and enqueues into corresponding queues without duplicate entries.
    pub(crate) fn mark_dirty(&mut self, slot: NodeSlotKey, flags: DirtyFlags) {
        if flags.is_empty() {
            return;
        }
        let Some(node) = self.slots.get_mut(slot) else {
            return;
        };
        if node.phase != NodePhase::Active {
            return;
        }
        let newly_added = flags & !node.dirty;
        node.dirty |= flags;

        if newly_added.contains(DirtyFlags::RECONCILE) {
            self.reconcile_queue.push(slot);
        }
        if newly_added.contains(DirtyFlags::PAINT) {
            self.paint_queue.push(slot);
        }
        if flags.contains(DirtyFlags::LAYOUT) {
            self.layout_dirty = true;
        }
        if flags.contains(DirtyFlags::HIT_TEST) {
            self.hit_test_dirty = true;
        }
    }

    pub(crate) fn note_topology_changed(&mut self) {
        self.topology_changed = true;
        self.layout_dirty = true;
        self.hit_test_dirty = true;
    }

    pub(crate) fn has_pending_reconcile(&self) -> bool {
        !self.reconcile_queue.is_empty()
    }

    pub(crate) fn has_pending_paint(&self) -> bool {
        !self.paint_queue.is_empty()
    }

    pub(crate) fn has_pending_retired(&self) -> bool {
        !self.retired_roots.is_empty()
    }

    pub(crate) fn is_layout_dirty(&self) -> bool {
        self.layout_dirty
    }

    pub(crate) fn clear_layout_dirty(&mut self) {
        self.layout_dirty = false;
    }

    pub(crate) fn take_topology_changed(&mut self) -> bool {
        std::mem::take(&mut self.topology_changed)
    }

    pub(crate) fn take_hit_test_dirty(&mut self) -> bool {
        std::mem::take(&mut self.hit_test_dirty)
    }

    /// Takes the current batch of reconcile-dirty slots sorted top-down by depth.
    pub(crate) fn take_reconcile_batch(&mut self) -> Vec<NodeSlotKey> {
        let mut batch = std::mem::take(&mut self.reconcile_queue);
        batch.retain(|&slot| {
            self.slots.get(slot).is_some_and(|node| {
                node.phase == NodePhase::Active && node.dirty.contains(DirtyFlags::RECONCILE)
            })
        });
        batch.sort_by_key(|&slot| self.slots.get(slot).map_or(u32::MAX, |n| n.depth));
        batch
    }

    /// Takes the current paint-dirty queue for inspection by the painting subsystem.
    pub(crate) fn take_paint_queue(&mut self) -> Vec<NodeSlotKey> {
        std::mem::take(&mut self.paint_queue)
    }

    /// Pushes deferred paint-dirty slots (active nodes not currently participating in layout)
    /// back into the paint queue without losing `DirtyFlags::PAINT` or accumulating dead slots.
    pub(crate) fn retain_deferred_paint_slots(&mut self, deferred: Vec<NodeSlotKey>) {
        for slot in deferred {
            if self.slots.get(slot).is_some_and(|node| {
                node.phase == NodePhase::Active && node.dirty.contains(DirtyFlags::PAINT)
            }) {
                self.paint_queue.push(slot);
            }
        }
    }

    /// Marks `root_slot` and its entire descendant subtree as [`NodePhase::Retired`].
    pub(crate) fn mark_subtree_retired(&mut self, root_slot: NodeSlotKey) {
        let mut stack = vec![root_slot];
        let mut marked_any = false;
        while let Some(slot) = stack.pop() {
            let Some(node) = self.slots.get_mut(slot) else {
                continue;
            };
            if node.phase == NodePhase::Retired {
                continue;
            }
            node.phase = NodePhase::Retired;
            node.parent = None;
            marked_any = true;
            for &child in &node.children {
                stack.push(child);
            }
        }
        if marked_any {
            self.retired_roots.push(root_slot);
            self.note_topology_changed();
        }
    }

    /// Unmounts queued retired subtrees in post-order (children before parent), notifies
    /// `on_removed` for companion subsystem cleanup, and compacts invalidation queues.
    pub(crate) fn drain_retired(
        &mut self,
        window: WindowId,
        mut app: AppScope<'_>,
        mut on_removed: impl FnMut(NodeSlotKey),
    ) -> bool {
        if self.retired_roots.is_empty() {
            return false;
        }
        let roots = std::mem::take(&mut self.retired_roots);
        let mut post_order = Vec::new();
        let mut stack = Vec::new();
        for root in roots {
            stack.push((root, false));
            while let Some((slot, expanded)) = stack.pop() {
                if expanded {
                    post_order.push(slot);
                    continue;
                }
                let Some(node) = self.slots.get(slot) else {
                    continue;
                };
                stack.push((slot, true));
                for &child in node.children.iter().rev() {
                    stack.push((child, false));
                }
            }
        }

        for slot in post_order {
            let Some(mut record) = self.slots.remove(slot) else {
                continue;
            };
            on_removed(slot);
            if let Some(mut payload) = record.payload.take() {
                let id = ElementId {
                    tree: self.domain,
                    slot,
                };
                let mut scope = UnmountScope::new(id, window, app.reborrow());
                payload.unmount(&mut scope);
            }
        }

        self.paint_queue.retain(|&slot| {
            self.slots.get(slot).is_some_and(|n| {
                n.phase == NodePhase::Active && n.dirty.contains(DirtyFlags::PAINT)
            })
        });
        self.reconcile_queue.retain(|&slot| {
            self.slots.get(slot).is_some_and(|n| {
                n.phase == NodePhase::Active && n.dirty.contains(DirtyFlags::RECONCILE)
            })
        });

        true
    }

    /// Temporarily leases the payload out of an active node slot for callback execution.
    ///
    /// Panics on reentrant borrow of the same executing node.
    pub(crate) fn lease_active_payload(
        &mut self,
        id: ElementId,
    ) -> Option<Box<dyn MountedPayload>> {
        if id.tree != self.domain {
            return None;
        }
        self.lease_slot_payload(id.slot)
    }

    pub(crate) fn lease_slot_payload(
        &mut self,
        slot: NodeSlotKey,
    ) -> Option<Box<dyn MountedPayload>> {
        let node = self.slots.get_mut(slot)?;
        if node.phase != NodePhase::Active {
            return None;
        }
        Some(
            node.payload
                .take()
                .expect("reentrant borrow of executing element node"),
        )
    }

    /// Leases a slot's payload for terminal synthetic interaction cancellation (`Focus(false)`,
    /// `PointerKind::Cancel`, `PointerKind::Leave`) prior to `Element::unmount`.
    pub(crate) fn lease_slot_payload_for_cleanup(
        &mut self,
        slot: NodeSlotKey,
    ) -> Option<Box<dyn MountedPayload>> {
        let node = self.slots.get_mut(slot)?;
        if !matches!(node.phase, NodePhase::Active | NodePhase::Retired) {
            return None;
        }
        node.payload.take()
    }

    pub(crate) fn restore_payload(
        &mut self,
        slot: NodeSlotKey,
        payload: Box<dyn MountedPayload>,
        extra_dirty: DirtyFlags,
    ) {
        let node = self
            .slots
            .get_mut(slot)
            .expect("leased node slot cannot be physically removed during callback");
        node.payload = Some(payload);
        if !extra_dirty.is_empty() {
            self.mark_dirty(slot, extra_dirty);
        }
    }

    /// Unmounts and reclaims all remaining nodes in post-order during window teardown.
    pub(crate) fn unmount_all(&mut self, window: WindowId, mut app: AppScope<'_>) {
        if let Some(root) = self.root.take() {
            self.mark_subtree_retired(root);
        }
        let _ = self.drain_retired(window, app.reborrow(), |_| {});
        self.reconcile_queue.clear();
        self.paint_queue.clear();
        self.layout_dirty = false;
        self.hit_test_dirty = false;
        self.topology_changed = false;
    }
}
