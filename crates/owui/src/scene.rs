//! Drawing primitives, element-local recording canvas, per-node paint cache, and composed scene.

// TODO(units): Centralize logical-to-physical pixel rounding and half-open clip edge rules at the presentation/IME boundary.

use std::marker::PhantomData;
use std::sync::Arc;

use slotmap::SecondaryMap;

use crate::color::Color;
use crate::element::ElementId;
use crate::element::nodes::MountedNodes;
use crate::element::payload::{DirtyFlags, NodePhase};
use crate::identity::NodeSlotKey;
use crate::layout::spatial::WindowLayout;
use crate::layout::{Point, Rect, Size};

/// Element-local drawing command recorded into a [`Canvas`].
#[derive(Clone, Debug, PartialEq)]
pub enum Primitive {
    FillRect {
        rect: Rect,
        color: Color,
    },
    StrokeRect {
        rect: Rect,
        color: Color,
        width: f32,
    },
    Text {
        origin: Point,
        text: Arc<str>,
        color: Color,
    },
    // TODO(more primitive): image, buffer
}

/// Write-only recording target supplied to [`crate::element::Element::paint`] and
/// [`crate::element::Element::paint_foreground`].
///
/// Coordinates are relative to the executing element's own layout origin.
pub struct Canvas<'a> {
    commands: &'a mut Vec<Primitive>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl<'a> Canvas<'a> {
    pub(crate) fn new(commands: &'a mut Vec<Primitive>) -> Self {
        Self {
            commands,
            _not_send_sync: PhantomData,
        }
    }

    /// Appends a filled axis-aligned rectangle in element-local logical coordinates.
    ///
    /// # Panics
    ///
    /// Panics if `rect` or `color` contains non-finite values or negative dimensions.
    pub fn fill_rect(&mut self, rect: Rect, color: Color) {
        assert!(
            rect.is_valid(),
            "Canvas::fill_rect: rect must have finite origin, finite nonnegative size, and finite bounds: {rect:?}"
        );
        assert!(
            color.is_finite(),
            "Canvas::fill_rect: color channels must be finite: {color:?}"
        );
        if rect.size.width > 0.0 && rect.size.height > 0.0 && color.a > 0.0 {
            self.commands.push(Primitive::FillRect { rect, color });
        }
    }

    /// Appends a rectangular stroke in element-local logical coordinates.
    ///
    /// # Panics
    ///
    /// Panics if `rect`, `color`, or `width` is invalid, negative, or non-finite.
    pub fn stroke_rect(&mut self, rect: Rect, color: Color, width: f32) {
        assert!(
            rect.is_valid(),
            "Canvas::stroke_rect: rect must have finite origin, finite nonnegative size, and finite bounds: {rect:?}"
        );
        assert!(
            color.is_finite(),
            "Canvas::stroke_rect: color channels must be finite: {color:?}"
        );
        assert!(
            width.is_finite() && width >= 0.0,
            "Canvas::stroke_rect: stroke width must be finite and nonnegative: {width}"
        );
        if width > 0.0 && rect.size.width > 0.0 && rect.size.height > 0.0 && color.a > 0.0 {
            self.commands
                .push(Primitive::StrokeRect { rect, color, width });
        }
    }

    /// Appends unshaped verification text at an element-local logical `origin`.
    ///
    /// # Panics
    ///
    /// Panics if `origin` or `color` is non-finite.
    pub fn draw_text(&mut self, origin: Point, text: impl Into<Arc<str>>, color: Color) {
        assert!(
            origin.is_finite(),
            "Canvas::draw_text: origin must be finite: {origin:?}"
        );
        assert!(
            color.is_finite(),
            "Canvas::draw_text: color channels must be finite: {color:?}"
        );
        let text = text.into();
        if !text.is_empty() && color.a > 0.0 {
            self.commands.push(Primitive::Text {
                origin,
                text,
                color,
            });
        }
    }
}

/// One positioned, clipped batch of local primitives emitted in visual painting order.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawGroup {
    pub element: ElementId,
    pub window_origin: Point,
    pub clip: Option<Rect>,
    pub primitives: Arc<[Primitive]>,
}

/// Composed presentation output of one settled window frame, derived from shared spatial projection.
#[derive(Debug, Default)]
pub struct Scene {
    groups: Vec<DrawGroup>,
    revision: u64,
}

impl Scene {
    pub fn groups(&self) -> &[DrawGroup] {
        &self.groups
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[cfg(test)]
    pub(crate) fn from_groups(groups: Vec<DrawGroup>) -> Self {
        Self {
            groups,
            revision: 1,
        }
    }
}

#[derive(Clone)]
struct CachedBatch {
    bounds: Rect,
    primitives: Arc<[Primitive]>,
}

#[derive(Default)]
struct NodePaintRecord {
    before: Option<CachedBatch>,
    after: Option<CachedBatch>,
}

enum ComposeStep {
    Enter(NodeSlotKey),
    Foreground(NodeSlotKey),
}

fn compute_batch_bounds(primitives: &[Primitive], scale_factor: f64) -> Option<Rect> {
    if primitives.is_empty() {
        return None;
    }

    let scale = if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    // Match `software.rs` physical texel quantization with a 1-pixel conservative margin so
    // overflowing text never pops prematurely while off-screen text rows cull cleanly.
    let texel_logical = (((1.75 * scale).round().max(1.0) / scale) as f32).max(1.75);

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for prim in primitives {
        let rect = match prim {
            Primitive::FillRect { rect, .. } | Primitive::StrokeRect { rect, .. } => *rect,
            Primitive::Text { origin, text, .. } => {
                let mut max_cols = 0_usize;
                let mut cur_cols = 0_usize;
                let mut lines = 1_usize;
                for ch in text.chars() {
                    match ch {
                        '\n' => {
                            max_cols = max_cols.max(cur_cols);
                            cur_cols = 0;
                            lines += 1;
                        }
                        '\r' => {}
                        '\t' => cur_cols += 32,
                        c if (' '..='~').contains(&c) => cur_cols += 8,
                        _ => cur_cols += 16,
                    }
                }
                max_cols = max_cols.max(cur_cols);
                let width = (max_cols as f32) * texel_logical + 2.0;
                let height = ((lines * 10) as f32) * texel_logical + 2.0;
                Rect::new(*origin, Size::new(width, height))
            }
        };

        min_x = min_x.min(rect.origin.x);
        min_y = min_y.min(rect.origin.y);
        max_x = max_x.max(rect.origin.x + rect.size.width);
        max_y = max_y.max(rect.origin.y + rect.size.height);
    }

    (max_x > min_x && max_y > min_y).then(|| {
        Rect::new(
            Point::new(min_x, min_y),
            Size::new(max_x - min_x, max_y - min_y),
        )
    })
}

fn is_batch_visible(
    local_bounds: Rect,
    window_origin: Point,
    ancestor_clip: Option<Rect>,
    viewport_rect: Option<Rect>,
) -> bool {
    let world_bounds = Rect::new(
        Point::new(
            window_origin.x + local_bounds.origin.x,
            window_origin.y + local_bounds.origin.y,
        ),
        local_bounds.size,
    );
    if let Some(clip) = ancestor_clip
        && !world_bounds.intersects(clip)
    {
        return false;
    }
    if let Some(viewport) = viewport_rect
        && !world_bounds.intersects(viewport)
    {
        return false;
    }
    true
}

/// Retains element-local `paint` and `paint_foreground` primitive chunks with precomputed local
/// bounding boxes so pure spatial moves recompose [`Scene`] while culling off-viewport batches.
#[derive(Default)]
pub(crate) struct WindowPainter {
    cache: SecondaryMap<NodeSlotKey, NodePaintRecord>,
    scratch_before: Vec<Primitive>,
    scratch_after: Vec<Primitive>,
    traversal_stack: Vec<ComposeStep>,
    scene: Scene,
    last_recorded_scale_bits: Option<u64>,
    recompose_needed: bool,
}

impl WindowPainter {
    pub(crate) fn remove_slot(&mut self, slot: NodeSlotKey) {
        if self
            .cache
            .remove(slot)
            .is_some_and(|rec| rec.before.is_some() || rec.after.is_some())
        {
            self.recompose_needed = true;
        }
    }

    pub(crate) fn mark_recompose_needed(&mut self) {
        self.recompose_needed = true;
    }

    /// Re-records dirty participating nodes and recomposes `Scene` if any node recording or the
    /// spatial projection changed.
    pub(crate) fn prepare_scene(
        &mut self,
        nodes: &mut MountedNodes,
        layout: &WindowLayout,
    ) -> &Scene {
        let scale = layout.scale_factor();
        let scale_bits = scale.to_bits();
        if self.last_recorded_scale_bits != Some(scale_bits) {
            self.last_recorded_scale_bits = Some(scale_bits);
            // Refresh conservative text bounds in cached batches if DPI scale changed without repaint.
            for (_, rec) in &mut self.cache {
                if let Some(batch) = rec.before.as_mut()
                    && let Some(bounds) = compute_batch_bounds(&batch.primitives, scale)
                {
                    batch.bounds = bounds;
                }
                if let Some(batch) = rec.after.as_mut()
                    && let Some(bounds) = compute_batch_bounds(&batch.primitives, scale)
                {
                    batch.bounds = bounds;
                }
            }
            self.recompose_needed = true;
        }

        let dirty_queue = nodes.take_paint_queue();
        let mut deferred = Vec::new();
        let mut recorded_any = false;

        for slot in dirty_queue {
            let is_dirty_active = nodes.get(slot).is_some_and(|node| {
                node.phase == NodePhase::Active && node.dirty.contains(DirtyFlags::PAINT)
            });
            if !is_dirty_active {
                continue;
            }

            if !layout.is_participating(slot) {
                deferred.push(slot);
                continue;
            }

            if let Some(node) = nodes.get_mut(slot) {
                node.dirty.remove(DirtyFlags::PAINT);
            }

            let size = layout.node_size(slot);
            self.scratch_before.clear();
            self.scratch_after.clear();

            if let Some(node) = nodes.get(slot)
                && let Some(payload) = node.payload.as_ref()
            {
                let mut before_canvas = Canvas::new(&mut self.scratch_before);
                payload.paint(&mut before_canvas, size);

                let mut after_canvas = Canvas::new(&mut self.scratch_after);
                payload.paint_foreground(&mut after_canvas, size);
            }

            let before =
                compute_batch_bounds(&self.scratch_before, scale).map(|bounds| CachedBatch {
                    bounds,
                    primitives: Arc::<[Primitive]>::from(self.scratch_before.as_slice()),
                });
            let after =
                compute_batch_bounds(&self.scratch_after, scale).map(|bounds| CachedBatch {
                    bounds,
                    primitives: Arc::<[Primitive]>::from(self.scratch_after.as_slice()),
                });

            self.cache.insert(slot, NodePaintRecord { before, after });
            recorded_any = true;
        }

        if !deferred.is_empty() {
            nodes.retain_deferred_paint_slots(deferred);
        }

        if recorded_any || self.recompose_needed {
            self.recompose_scene(nodes, layout);
            self.recompose_needed = false;
        }

        &self.scene
    }

    fn recompose_scene(&mut self, nodes: &MountedNodes, layout: &WindowLayout) {
        self.scene.groups.clear();
        self.scene.revision = self.scene.revision.wrapping_add(1);

        let Some(root_slot) = nodes.root_slot() else {
            return;
        };

        let viewport_size = layout.viewport_size();
        let viewport_rect = viewport_size
            .is_positive()
            .then(|| Rect::new(Point::ZERO, viewport_size));

        self.traversal_stack.clear();
        self.traversal_stack.push(ComposeStep::Enter(root_slot));

        while let Some(step) = self.traversal_stack.pop() {
            match step {
                ComposeStep::Enter(slot) => {
                    let Some(pose) = layout.pose(slot) else {
                        continue;
                    };
                    let Some(node) = nodes.get(slot) else {
                        continue;
                    };
                    if node.phase != NodePhase::Active {
                        continue;
                    }

                    if !pose.is_ancestor_clipped_out()
                        && let Some(rec) = self.cache.get(slot)
                    {
                        if let Some(before) = rec.before.as_ref()
                            && is_batch_visible(
                                before.bounds,
                                pose.window_origin,
                                pose.ancestor_clip,
                                viewport_rect,
                            )
                        {
                            self.scene.groups.push(DrawGroup {
                                element: nodes.id_for(slot),
                                window_origin: pose.window_origin,
                                clip: pose.ancestor_clip,
                                primitives: Arc::clone(&before.primitives),
                            });
                        }
                        if let Some(after) = rec.after.as_ref()
                            && is_batch_visible(
                                after.bounds,
                                pose.window_origin,
                                pose.ancestor_clip,
                                viewport_rect,
                            )
                        {
                            self.traversal_stack.push(ComposeStep::Foreground(slot));
                        }
                    }

                    let children_within_viewport = !pose.are_children_clipped_out()
                        && match (pose.child_clip, viewport_rect) {
                            (Some(clip), Some(vp)) => clip.intersects(vp),
                            _ => true,
                        };
                    if children_within_viewport {
                        for &child in node.children.iter().rev() {
                            if layout.is_participating(child) {
                                self.traversal_stack.push(ComposeStep::Enter(child));
                            }
                        }
                    }
                }
                ComposeStep::Foreground(slot) => {
                    let Some(pose) = layout.pose(slot) else {
                        continue;
                    };
                    if let Some(after) = self.cache.get(slot).and_then(|rec| rec.after.as_ref()) {
                        self.scene.groups.push(DrawGroup {
                            element: nodes.id_for(slot),
                            window_origin: pose.window_origin,
                            clip: pose.ancestor_clip,
                            primitives: Arc::clone(&after.primitives),
                        });
                    }
                }
            }
        }
    }
}
