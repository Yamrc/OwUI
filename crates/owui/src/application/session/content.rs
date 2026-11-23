//! Per-window composition of tree topology, layout projection, input routing, and scene painting.

use crate::application::AppScope;
use crate::application::mailbox::NodeUpdateTask;
use crate::element::nodes::MountedNodes;
use crate::element::payload::DirtyFlags;
use crate::element::reconcile::{flush_retired_subtrees, reconcile_dirty_subtrees};
use crate::element::{Element, ElementId};
use crate::input::{InputEvent, WindowInteraction};
use crate::layout::spatial::WindowLayout;
use crate::platform::SurfaceMetrics;
use crate::scene::{Scene, WindowPainter};
use crate::view::{Rebuild, ViewScope};
use crate::window::WindowId;

/// Per-window domain state kept physically disjoint from [`super::state::AppState`] so callbacks
/// can mutably borrow [`AppScope`] and [`crate::window::WindowScope`] without `RefCell`.
pub(crate) struct WindowContent {
    window: WindowId,
    pub(crate) nodes: MountedNodes,
    pub(crate) layout: WindowLayout,
    pub(crate) interaction: WindowInteraction,
    pub(crate) painter: WindowPainter,
    redraw_needed: bool,
}

impl WindowContent {
    pub(crate) fn mount_root<E: Element>(window: WindowId, element: E, app: AppScope<'_>) -> Self {
        let mut focus_requests = Vec::new();
        let nodes = MountedNodes::mount_root(window, element, app, &mut focus_requests);
        let mut interaction = WindowInteraction::default();
        if !focus_requests.is_empty() {
            interaction.queue_focus_requests(window, &nodes, focus_requests);
        }
        let mut painter = WindowPainter::default();
        painter.mark_recompose_needed();

        Self {
            window,
            nodes,
            layout: WindowLayout::default(),
            interaction,
            painter,
            redraw_needed: true,
        }
    }

    pub(crate) fn has_pending_logical_work(&self, metrics: SurfaceMetrics) -> bool {
        self.layout.needs_metrics_settlement(metrics)
            || self.nodes.has_pending_reconcile()
            || self.nodes.has_pending_retired()
            || self.nodes.is_layout_dirty()
            || self.layout.is_projection_dirty()
            || self.interaction.has_pending_work()
    }

    pub(crate) fn mark_redraw_needed(&mut self) {
        self.redraw_needed = true;
    }

    pub(crate) fn is_redraw_needed(&self) -> bool {
        self.redraw_needed
    }

    fn current_metrics(&self, app: &mut AppScope<'_>) -> (crate::layout::Size, f64) {
        let win = app.window_unchecked(self.window);
        (win.surface_logical_size(), win.scale_factor())
    }

    /// Executes one deterministic wave of logical settlement:
    /// `Pre-Reconcile Deferred Pointer/Actions` -> `Reconcile` -> `Retire` ->
    /// `Layout & Spatial Projection` -> `Post-Layout Focus & Stationary Hover`.
    ///
    /// When `allow_stationary_hover` is `false` (used on the final oscillation-breaker wave),
    /// layout, projection, and focus settle completely without re-firing stationary hover events.
    pub(crate) fn settle_logical(&mut self, mut app: AppScope<'_>, allow_stationary_hover: bool) {
        if !app.is_window_admissible(self.window) {
            return;
        }

        if self.interaction.flush_pre_reconcile_deferred(
            self.window,
            &mut self.nodes,
            &mut self.layout,
            app.reborrow(),
        ) {
            self.redraw_needed = true;
        }
        if !app.is_window_admissible(self.window) {
            return;
        }

        let mut reconcile_focus_requests = Vec::new();
        if self.nodes.has_pending_reconcile() {
            reconcile_dirty_subtrees(
                self.window,
                &mut self.nodes,
                &mut self.layout,
                &mut self.interaction,
                &mut self.painter,
                app.reborrow(),
                &mut reconcile_focus_requests,
            );
            self.redraw_needed = true;
        }
        if !app.is_window_admissible(self.window) {
            return;
        }
        if !reconcile_focus_requests.is_empty() {
            self.interaction.queue_focus_requests(
                self.window,
                &self.nodes,
                reconcile_focus_requests,
            );
        }

        let topology_changed = self.nodes.take_topology_changed();
        let retired_any = flush_retired_subtrees(
            self.window,
            &mut self.nodes,
            &mut self.layout,
            &mut self.interaction,
            &mut self.painter,
            app.reborrow(),
        );
        if retired_any {
            self.redraw_needed = true;
        }
        if !app.is_window_admissible(self.window) {
            return;
        }

        let (viewport_size, scale_factor) = self.current_metrics(&mut app);
        let projection_changed = self.layout.settle_layout_and_projection(
            &mut self.nodes,
            viewport_size,
            scale_factor,
            topology_changed || retired_any,
        );
        let hit_dirty = self.nodes.take_hit_test_dirty();
        if projection_changed {
            self.painter.mark_recompose_needed();
            self.redraw_needed = true;
        }

        self.interaction.settle_post_layout(
            self.window,
            &mut self.nodes,
            &mut self.layout,
            app.reborrow(),
            allow_stationary_hover && (projection_changed || hit_dirty),
        );
        if !app.is_window_admissible(self.window) {
            return;
        }

        if self.nodes.has_pending_paint() {
            self.redraw_needed = true;
        }
    }

    pub(crate) fn set_window_focused(&mut self, mut app: AppScope<'_>, focused: bool) {
        self.interaction.set_window_focused(
            self.window,
            &mut self.nodes,
            &mut self.layout,
            app.reborrow(),
            focused,
        );
        if self.nodes.has_pending_paint() || self.layout.is_projection_dirty() {
            self.redraw_needed = true;
        }
    }

    pub(crate) fn route_input(&mut self, mut app: AppScope<'_>, event: InputEvent) {
        self.interaction.route_input(
            self.window,
            &mut self.nodes,
            &mut self.layout,
            app.reborrow(),
            event,
        );
        if self.nodes.has_pending_paint() || self.layout.is_projection_dirty() {
            self.redraw_needed = true;
        }
    }

    pub(crate) fn prepare_scene(&mut self) -> &Scene {
        self.redraw_needed = false;
        self.painter.prepare_scene(&mut self.nodes, &self.layout)
    }

    pub(crate) fn run_node_update(
        &mut self,
        target: ElementId,
        task: NodeUpdateTask,
        mut app: AppScope<'_>,
    ) {
        let Some(mut payload) = self.nodes.lease_active_payload(target) else {
            return;
        };

        let mut focus_requests = Vec::new();
        let rebuild = {
            let scope =
                ViewScope::<()>::new(target, self.window, app.reborrow(), &mut focus_requests);
            task(payload.state_any_mut(), scope)
        };

        let extra_dirty = if rebuild == Rebuild::This {
            self.layout
                .invalidate_measure_chain(&self.nodes, target.slot);
            DirtyFlags::all()
        } else {
            DirtyFlags::empty()
        };
        self.nodes
            .restore_payload(target.slot, payload, extra_dirty);

        if rebuild == Rebuild::This {
            self.redraw_needed = true;
        }
        if !focus_requests.is_empty() && app.is_window_admissible(self.window) {
            self.interaction
                .queue_focus_requests(self.window, &self.nodes, focus_requests);
        }
    }

    pub(crate) fn close(&mut self, mut app: AppScope<'_>) {
        self.interaction.cancel_all_for_close(
            self.window,
            &mut self.nodes,
            &mut self.layout,
            app.reborrow(),
        );
        self.nodes.unmount_all(self.window, app);
        self.redraw_needed = false;
    }
}
