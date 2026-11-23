//! Node lifecycle phases, invalidation flags, and type-erased element/state payloads.

use std::any::{Any, TypeId};

use bitflags::bitflags;

use crate::input::{EventDispatch, InputEvent, Propagation};
use crate::layout::{Constraints, LayoutPass, Point, Size};
use crate::scene::Canvas;

use super::{ChildReconciler, Element, UnmountScope};

bitflags! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct DirtyFlags: u8 {
        const RECONCILE = 1 << 0;
        const LAYOUT    = 1 << 1;
        const PAINT     = 1 << 2;
        const HIT_TEST  = 1 << 3;
    }
}

/// Lifecycle phase of a node slot inside [`super::nodes::MountedNodes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodePhase {
    Mounting,
    Active,
    Retired,
}

pub(crate) trait MountedPayload: Any {
    fn element_type_id(&self) -> TypeId;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn state_any_mut(&mut self) -> &mut dyn Any;
    fn reconcile(&mut self, children: &mut ChildReconciler);
    fn layout(&mut self, pass: &mut LayoutPass, constraints: Constraints) -> Size;
    fn hit_test(&self, size: Size, local_point: Point) -> bool;
    fn event(&mut self, event: &InputEvent, dispatch: &mut EventDispatch) -> Propagation;
    fn paint(&self, canvas: &mut Canvas, size: Size);
    fn paint_foreground(&self, canvas: &mut Canvas, size: Size);
    fn unmount(&mut self, scope: &mut UnmountScope);
}

pub(crate) struct PayloadEntry<E: Element> {
    pub(crate) element: E,
    pub(crate) state: E::State,
}

impl<E: Element> MountedPayload for PayloadEntry<E> {
    fn element_type_id(&self) -> TypeId {
        TypeId::of::<E>()
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn state_any_mut(&mut self) -> &mut dyn Any {
        &mut self.state
    }

    fn reconcile(&mut self, children: &mut ChildReconciler) {
        self.element.reconcile(&mut self.state, children);
    }

    fn layout(&mut self, pass: &mut LayoutPass, constraints: Constraints) -> Size {
        self.element.layout(&mut self.state, pass, constraints)
    }

    fn hit_test(&self, size: Size, local_point: Point) -> bool {
        self.element.hit_test(&self.state, size, local_point)
    }

    fn event(&mut self, event: &InputEvent, dispatch: &mut EventDispatch) -> Propagation {
        self.element.event(&mut self.state, event, dispatch)
    }

    fn paint(&self, canvas: &mut Canvas, size: Size) {
        self.element.paint(&self.state, canvas, size);
    }

    fn paint_foreground(&self, canvas: &mut Canvas, size: Size) {
        self.element.paint_foreground(&self.state, canvas, size);
    }

    fn unmount(&mut self, scope: &mut UnmountScope) {
        self.element.unmount(&mut self.state, scope);
    }
}
