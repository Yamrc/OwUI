//! Per-window measurement cache, layout execution, shared spatial projection, and reverse hit-test.

use std::marker::PhantomData;

use slotmap::SecondaryMap;

use crate::element::ElementId;
use crate::element::nodes::MountedNodes;
use crate::element::payload::{DirtyFlags, NodePhase};
use crate::identity::NodeSlotKey;
use crate::platform::SurfaceMetrics;

use super::{Constraints, LayoutPass, Point, Rect, Size};

#[derive(Clone, Copy, Debug)]
pub(crate) struct LayoutEnv {
    pub(crate) viewport_size: Size,
    pub(crate) scale_factor: f64,
    pub(crate) scale_bits: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MeasureCacheKey {
    constraints: Constraints,
    viewport_size: Size,
    scale_factor_bits: u64,
}

#[derive(Clone, Debug, Default)]
struct LayoutNode {
    origin: Point,
    size: Size,
    content_offset: Point,
    clip_children: bool,
    measured_by_parent: bool,
    measured_children: Vec<NodeSlotKey>,
    cached_measure: Option<(MeasureCacheKey, Size)>,
}

/// Settled window-space pose and clip derived from `WindowLayout` for both hit-testing and painting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SpatialPose {
    pub(crate) slot: NodeSlotKey,
    pub(crate) window_origin: Point,
    pub(crate) size: Size,
    /// Ancestor clip constraining this node's own paint and self hit-test (`None` = unclipped,
    /// `Some(rect)` with zero area = completely clipped out).
    pub(crate) ancestor_clip: Option<Rect>,
    /// Clip forwarded to this node's direct children (intersects `ancestor_clip` with own box when
    /// `clip_children` is enabled).
    pub(crate) child_clip: Option<Rect>,
}

impl SpatialPose {
    #[inline]
    pub(crate) fn to_local(self, window_point: Point) -> Point {
        Point::new(
            window_point.x - self.window_origin.x,
            window_point.y - self.window_origin.y,
        )
    }

    pub(crate) fn is_ancestor_clipped_out(self) -> bool {
        self.ancestor_clip
            .is_some_and(|clip| clip.size.width <= 0.0 || clip.size.height <= 0.0)
    }

    pub(crate) fn are_children_clipped_out(self) -> bool {
        self.child_clip
            .is_some_and(|clip| clip.size.width <= 0.0 || clip.size.height <= 0.0)
    }
}

/// Stack-inline traversal buffer avoiding heap allocation on high-frequency pointer hit-tests for
/// normal UI depths while spilling safely to a `Vec` on deep trees.
struct InlineStack<T: Copy + Default, const N: usize> {
    inline: [T; N],
    inline_len: usize,
    spill: Vec<T>,
}

impl<T: Copy + Default, const N: usize> InlineStack<T, N> {
    fn new() -> Self {
        Self {
            inline: [T::default(); N],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, item: T) {
        if self.spill.is_empty() && self.inline_len < N {
            self.inline[self.inline_len] = item;
            self.inline_len += 1;
        } else {
            self.spill.push(item);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        if let Some(spilled) = self.spill.pop() {
            return Some(spilled);
        }
        if self.inline_len > 0 {
            self.inline_len -= 1;
            Some(self.inline[self.inline_len])
        } else {
            None
        }
    }
}

fn intersect_rects(a: Rect, b: Rect) -> Rect {
    let min_x = a.origin.x.max(b.origin.x);
    let min_y = a.origin.y.max(b.origin.y);
    let max_x = (a.origin.x + a.size.width).min(b.origin.x + b.size.width);
    let max_y = (a.origin.y + a.size.height).min(b.origin.y + b.size.height);
    if max_x <= min_x || max_y <= min_y {
        Rect::new(Point::new(min_x, min_y), Size::ZERO)
    } else {
        Rect::new(
            Point::new(min_x, min_y),
            Size::new(max_x - min_x, max_y - min_y),
        )
    }
}

fn merge_clip(ancestor: Option<Rect>, next: Rect) -> Option<Rect> {
    Some(match ancestor {
        Some(existing) => intersect_rects(existing, next),
        None => next,
    })
}

/// Per-window layout cache and settled spatial projection.
#[derive(Default)]
pub(crate) struct WindowLayout {
    records: SecondaryMap<NodeSlotKey, LayoutNode>,
    poses: SecondaryMap<NodeSlotKey, SpatialPose>,
    scratch_poses: SecondaryMap<NodeSlotKey, SpatialPose>,
    projection_stack: Vec<(NodeSlotKey, Point, Option<Rect>)>,
    projection_dirty: bool,
    last_viewport_size: Option<Size>,
    last_scale_factor: Option<f64>,
    last_scale_bits: Option<u64>,
}

impl WindowLayout {
    pub(crate) fn remove_slot(&mut self, slot: NodeSlotKey) {
        let _ = self.records.remove(slot);
        let _ = self.scratch_poses.remove(slot);
        if self.poses.remove(slot).is_some() {
            self.projection_dirty = true;
        }
    }

    /// Reports whether the window's confirmed [`SurfaceMetrics`] differ from the last settled layout.
    pub(crate) fn needs_metrics_settlement(&self, metrics: SurfaceMetrics) -> bool {
        self.last_viewport_size != Some(metrics.logical_size())
            || self.last_scale_bits != Some(metrics.scale_factor().to_bits())
    }

    pub(crate) fn viewport_size(&self) -> Size {
        self.last_viewport_size.unwrap_or(Size::ZERO)
    }

    pub(crate) fn scale_factor(&self) -> f64 {
        self.last_scale_factor.unwrap_or(1.0)
    }

    /// Clears `cached_measure` for `slot` and every ancestor along its parent chain.
    pub(crate) fn invalidate_measure_chain(&mut self, nodes: &MountedNodes, slot: NodeSlotKey) {
        let mut cursor = Some(slot);
        while let Some(current) = cursor {
            if let Some(rec) = self.records.get_mut(current) {
                if rec.cached_measure.is_none() && current != slot {
                    break;
                }
                rec.cached_measure = None;
            }
            cursor = nodes.get(current).and_then(|n| n.parent);
        }
    }

    /// Updates `content_offset` from an event or action turn without running layout.
    ///
    /// Takes effect in strict call order at the next spatial projection pass.
    pub(crate) fn set_content_offset(&mut self, slot: NodeSlotKey, offset: Point) {
        assert!(
            offset.is_finite(),
            "content_offset must have finite coordinates: {offset:?}"
        );
        let rec = self.records_entry_mut(slot);
        if rec.content_offset != offset {
            rec.content_offset = offset;
            self.projection_dirty = true;
        }
    }

    pub(crate) fn is_participating(&self, slot: NodeSlotKey) -> bool {
        self.poses.contains_key(slot)
    }

    pub(crate) fn node_size(&self, slot: NodeSlotKey) -> Size {
        self.records.get(slot).map_or(Size::ZERO, |rec| rec.size)
    }

    pub(crate) fn pose(&self, slot: NodeSlotKey) -> Option<SpatialPose> {
        self.poses.get(slot).copied()
    }

    pub(crate) fn is_projection_dirty(&self) -> bool {
        self.projection_dirty
    }

    fn records_entry_mut(&mut self, slot: NodeSlotKey) -> &mut LayoutNode {
        if !self.records.contains_key(slot) {
            self.records.insert(slot, LayoutNode::default());
        }
        self.records.get_mut(slot).expect("inserted layout record")
    }

    /// Runs root-down layout when `nodes.is_layout_dirty()` or window metrics changed, then
    /// rebuilds the shared spatial projection along explicit `measured_children` edges.
    ///
    /// Returns `true` if any projected pose, participation set, or sibling z-order changed.
    pub(crate) fn settle_layout_and_projection(
        &mut self,
        nodes: &mut MountedNodes,
        viewport_size: Size,
        scale_factor: f64,
        topology_changed: bool,
    ) -> bool {
        let scale_bits = scale_factor.to_bits();
        let metrics_changed = self.last_viewport_size != Some(viewport_size)
            || self.last_scale_bits != Some(scale_bits);
        if metrics_changed {
            self.last_viewport_size = Some(viewport_size);
            self.last_scale_factor = Some(scale_factor);
            self.last_scale_bits = Some(scale_bits);
            self.projection_dirty = true;
        }
        if topology_changed {
            self.projection_dirty = true;
        }

        let Some(root_slot) = nodes.root_slot() else {
            let had_poses = !self.poses.is_empty();
            self.poses.clear();
            self.scratch_poses.clear();
            self.projection_dirty = false;
            nodes.clear_layout_dirty();
            return had_poses || topology_changed;
        };

        let ran_layout = nodes.is_layout_dirty() || metrics_changed;
        if ran_layout {
            let env = LayoutEnv {
                viewport_size,
                scale_factor,
                scale_bits,
            };
            let root_constraints = Constraints::tight(viewport_size);
            let _ = self.measure_slot(nodes, root_slot, root_constraints, env);
            self.records_entry_mut(root_slot).origin = Point::ZERO;
            nodes.clear_layout_dirty();
        }

        if ran_layout || self.projection_dirty {
            let poses_changed = self.rebuild_projection(nodes, root_slot);
            self.projection_dirty = false;
            return poses_changed || topology_changed;
        }

        false
    }

    fn measure_slot(
        &mut self,
        nodes: &mut MountedNodes,
        slot: NodeSlotKey,
        constraints: Constraints,
        env: LayoutEnv,
    ) -> Size {
        let key = MeasureCacheKey {
            constraints,
            viewport_size: env.viewport_size,
            scale_factor_bits: env.scale_bits,
        };
        let node_layout_dirty = nodes
            .get(slot)
            .is_some_and(|n| n.dirty.contains(DirtyFlags::LAYOUT));

        if !node_layout_dirty
            && let Some((cached_key, cached_size)) =
                self.records.get(slot).and_then(|r| r.cached_measure)
            && cached_key == key
        {
            return cached_size;
        }

        if let Some(n) = nodes.get_mut(slot) {
            n.dirty.remove(DirtyFlags::LAYOUT);
        }

        {
            let rec = self.records_entry_mut(slot);
            rec.clip_children = false;
            rec.measured_children.clear();
        }
        if let Some(node) = nodes.get(slot) {
            for &child_slot in &node.children {
                if let Some(child_rec) = self.records.get_mut(child_slot) {
                    child_rec.origin = Point::ZERO;
                    child_rec.measured_by_parent = false;
                }
            }
        }

        let mut payload = nodes
            .lease_slot_payload(slot)
            .expect("measured slot must be active and not reentrantly leased");

        let measured_size = {
            let mut pass = LayoutPass {
                parent_slot: slot,
                layout: self,
                nodes,
                env,
                _not_send_sync: PhantomData,
            };
            payload.layout(&mut pass, constraints)
        };

        assert!(
            measured_size.is_valid(),
            "Element::layout returned non-finite or negative size {measured_size:?} for {:?}",
            nodes.id_for(slot)
        );
        assert!(
            measured_size.width >= constraints.min().width
                && measured_size.width <= constraints.max().width
                && measured_size.height >= constraints.min().height
                && measured_size.height <= constraints.max().height,
            "Element::layout returned size {measured_size:?} outside constraints {constraints:?} for {:?}",
            nodes.id_for(slot)
        );

        nodes.restore_payload(slot, payload, DirtyFlags::PAINT | DirtyFlags::HIT_TEST);

        let rec = self.records_entry_mut(slot);
        rec.size = measured_size;
        rec.cached_measure = Some((key, measured_size));
        self.projection_dirty = true;

        measured_size
    }

    fn rebuild_projection(&mut self, nodes: &MountedNodes, root_slot: NodeSlotKey) -> bool {
        self.scratch_poses.clear();
        self.projection_stack.clear();
        let mut any_pose_differed = false;

        if nodes.is_slot_active(root_slot) && self.records.contains_key(root_slot) {
            self.projection_stack.push((root_slot, Point::ZERO, None));
            while let Some((slot, parent_content_origin, ancestor_clip)) =
                self.projection_stack.pop()
            {
                if !nodes.is_slot_active(slot) {
                    continue;
                }
                let Some(rec) = self.records.get(slot) else {
                    continue;
                };

                let window_origin = Point::new(
                    parent_content_origin.x + rec.origin.x,
                    parent_content_origin.y + rec.origin.y,
                );
                assert!(
                    window_origin.is_finite()
                        && (window_origin.x + rec.size.width).is_finite()
                        && (window_origin.y + rec.size.height).is_finite(),
                    "projected window coordinates overflowed finite f32 at {:?}",
                    nodes.id_for(slot)
                );

                let own_box = Rect::new(window_origin, rec.size);
                let child_clip = if rec.clip_children {
                    merge_clip(ancestor_clip, own_box)
                } else {
                    ancestor_clip
                };

                let pose = SpatialPose {
                    slot,
                    window_origin,
                    size: rec.size,
                    ancestor_clip,
                    child_clip,
                };
                if self.poses.get(slot) != Some(&pose) {
                    any_pose_differed = true;
                }
                self.scratch_poses.insert(slot, pose);

                let child_content_origin = Point::new(
                    window_origin.x + rec.content_offset.x,
                    window_origin.y + rec.content_offset.y,
                );
                assert!(
                    child_content_origin.is_finite(),
                    "projected child content origin overflowed finite f32 at {:?}",
                    nodes.id_for(slot)
                );

                for &child in rec.measured_children.iter().rev() {
                    self.projection_stack
                        .push((child, child_content_origin, child_clip));
                }
            }
        }

        let changed = any_pose_differed || self.poses.len() != self.scratch_poses.len();
        std::mem::swap(&mut self.poses, &mut self.scratch_poses);
        self.scratch_poses.clear();
        changed
    }

    /// Reverse visual-order interactive hit-test over the settled spatial projection.
    pub(crate) fn hit_test(&self, nodes: &MountedNodes, window_point: Point) -> Option<ElementId> {
        if !window_point.is_finite() {
            return None;
        }
        let root = nodes.root_slot()?;
        self.hit_test_slot(nodes, root, window_point)
    }

    fn hit_test_slot(
        &self,
        nodes: &MountedNodes,
        slot: NodeSlotKey,
        window_point: Point,
    ) -> Option<ElementId> {
        let mut stack = InlineStack::<(NodeSlotKey, bool), 32>::new();
        stack.push((slot, false));

        while let Some((current, children_tested)) = stack.pop() {
            let Some(pose) = self.poses.get(current).copied() else {
                continue;
            };
            let Some(node) = nodes.get(current) else {
                continue;
            };

            if !children_tested {
                stack.push((current, true));
                let can_visit_children = !pose.are_children_clipped_out()
                    && pose
                        .child_clip
                        .is_none_or(|clip| clip.contains(window_point));
                if can_visit_children {
                    for &child in &node.children {
                        if self.poses.contains_key(child) {
                            stack.push((child, false));
                        }
                    }
                }
                continue;
            }

            if pose.is_ancestor_clipped_out() {
                continue;
            }
            if pose
                .ancestor_clip
                .is_some_and(|clip| !clip.contains(window_point))
            {
                continue;
            }

            // Test membership directly in the same element-local coordinate space delivered to
            // `EventDispatch::local_position` so IEEE-754 edge rounding agrees bit-for-bit without
            // clamping out-of-bounds drag coordinates.
            let local_point = pose.to_local(window_point);
            if !Rect::new(Point::ZERO, pose.size).contains(local_point) {
                continue;
            }

            if let Some(payload) = node.payload.as_ref()
                && payload.hit_test(pose.size, local_point)
            {
                return Some(nodes.id_for(current));
            }
        }
        None
    }
}

impl LayoutPass<'_> {
    /// Returns the window's current DPI scale factor.
    pub fn scale_factor(&self) -> f64 {
        self.env.scale_factor
    }

    /// Returns the window's current logical surface size.
    pub fn viewport_size(&self) -> Size {
        self.env.viewport_size
    }

    /// Returns the number of reconciled direct children.
    pub fn child_count(&self) -> usize {
        self.nodes
            .get(self.parent_slot)
            .map_or(0, |node| node.children.len())
    }

    /// Copies the [`ElementId`] of the direct child at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.child_count()`.
    pub fn child(&self, index: usize) -> ElementId {
        let slot = self
            .nodes
            .get(self.parent_slot)
            .expect("executing layout parent exists")
            .children[index];
        self.nodes.id_for(slot)
    }

    fn verify_direct_child(&self, child: ElementId, op: &str) -> NodeSlotKey {
        assert_eq!(
            child.tree,
            self.nodes.domain(),
            "LayoutPass::{op}({child:?}): child belongs to a different window tree"
        );
        let is_direct_child = self.nodes.get(child.slot).is_some_and(|node| {
            node.phase == NodePhase::Active && node.parent == Some(self.parent_slot)
        });
        assert!(
            is_direct_child,
            "LayoutPass::{op}({child:?}): target is not a direct reconciled child of {:?}",
            self.nodes.id_for(self.parent_slot)
        );
        child.slot
    }

    /// Measures a direct child under `constraints` and returns its finite size.
    ///
    /// # Panics
    ///
    /// Panics if `child` is not a live direct child of the executing element or if the child
    /// returns an out-of-bounds or non-finite size.
    pub fn measure(&mut self, child: ElementId, constraints: Constraints) -> Size {
        let child_slot = self.verify_direct_child(child, "measure");
        let size = self
            .layout
            .measure_slot(self.nodes, child_slot, constraints, self.env);

        let first_measure_in_pass = {
            let child_rec = self.layout.records_entry_mut(child_slot);
            !std::mem::replace(&mut child_rec.measured_by_parent, true)
        };
        if first_measure_in_pass {
            self.layout
                .records_entry_mut(self.parent_slot)
                .measured_children
                .push(child_slot);
        }

        size
    }

    /// Sets a direct child's parent-relative origin for the current layout pass.
    ///
    /// Direct children not explicitly placed during an executing `layout` pass default to
    /// [`Point::ZERO`]; placements from prior layout passes do not carry over when a parent
    /// re-executes `layout`.
    ///
    /// # Panics
    ///
    /// Panics if `child` is not a live direct child of the executing element or if `origin` is non-finite.
    pub fn place(&mut self, child: ElementId, origin: Point) {
        assert!(
            origin.is_finite(),
            "LayoutPass::place({child:?}): origin must be finite, got {origin:?}"
        );
        let child_slot = self.verify_direct_child(child, "place");
        let rec = self.layout.records_entry_mut(child_slot);
        if rec.origin != origin {
            rec.origin = origin;
            self.layout.projection_dirty = true;
        }
    }

    /// Translates the local coordinate origin of direct children without moving this element's
    /// own box, background/foreground paint, or clip rectangle.
    ///
    /// Unlike per-pass child placement and clipping, `content_offset` persists across layout
    /// passes and [`crate::input::EventDispatch::set_content_offset`] updates until overwritten.
    ///
    /// # Panics
    ///
    /// Panics if `offset` is non-finite.
    pub fn set_content_offset(&mut self, offset: Point) {
        assert!(
            offset.is_finite(),
            "LayoutPass::set_content_offset: offset must be finite, got {offset:?}"
        );
        let rec = self.layout.records_entry_mut(self.parent_slot);
        if rec.content_offset != offset {
            rec.content_offset = offset;
            self.layout.projection_dirty = true;
        }
    }

    /// Controls whether descendant rendering and pointer hit-testing are clipped to this element's box.
    ///
    /// Defaults to `false` at the start of each `layout` execution for this element.
    pub fn set_clip_children(&mut self, clip: bool) {
        let rec = self.layout.records_entry_mut(self.parent_slot);
        if rec.clip_children != clip {
            rec.clip_children = clip;
            self.layout.projection_dirty = true;
        }
    }
}
