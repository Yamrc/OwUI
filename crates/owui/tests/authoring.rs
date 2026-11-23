//! Compile-contract verification for downstream custom `Element` and `View` authoring.
//!
//! Ensures that external crates can:
//! - Implement `Element` for custom containers (iterating children via `child_count` / `child(i)`
//!   without borrow conflicts) and custom interactive leaves;
//! - Hold `!Send` and `!Clone` state (such as `Rc<RefCell<...>>`) inside `View` and `Element::State`
//!   while freely cloning and sending `ViewHandle<V>` and `Dispatcher` across threads;
//! - Store `BuildScope::child_view` / `child_view_with` declarations directly inside generic
//!   `+ 'static` downstream container elements;
//! - Borrow `scope.window()` and `scope.app()` sequentially without lifetime invariance deadlocks.

use std::cell::Cell;
use std::collections::hash_map::DefaultHasher;
use std::error::Error;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use owui::application::{AppScope, Dispatcher, PostError, RunError};
use owui::color::Color;
use owui::element::{
    ChildReconciler, Element, ElementExt, IntoElement, Key, MountScope, UpdateScope,
};
use owui::input::{
    CursorIcon, EventDispatch, EventPhase, InputEvent, PointerButton, PointerKind, Propagation,
};
use owui::layout::{Constraints, LayoutPass, Point, Rect, Size};
use owui::scene::Canvas;
use owui::view::{Action, BuildScope, Rebuild, View, ViewHandle, ViewScope};
use owui::window::{OpenWindowError, WindowOptions, WindowRequestError};

fn assert_send_sync_static<T: Send + Sync + Clone + 'static>() {}
fn assert_std_error_send_sync<E: Error + Send + Sync + 'static>() {}

struct NonCloneLocalToken(Rc<Cell<usize>>);

struct ExternalStack<A: IntoElement + 'static, B: IntoElement + 'static> {
    first: Option<A>,
    second: Option<B>,
}

impl<A: IntoElement + 'static, B: IntoElement + 'static> ExternalStack<A, B> {
    fn new(first: A, second: B) -> Self {
        Self {
            first: Some(first),
            second: Some(second),
        }
    }
}

impl<A: IntoElement + 'static, B: IntoElement + 'static> Element for ExternalStack<A, B> {
    type State = NonCloneLocalToken;

    fn mount(&mut self, _scope: &mut MountScope) -> Self::State {
        NonCloneLocalToken(Rc::new(Cell::new(0)))
    }

    fn reconcile(&mut self, _state: &mut Self::State, children: &mut ChildReconciler) {
        if let Some(first) = self.first.take() {
            children.push(first);
        }
        if let Some(second) = self.second.take() {
            children.push(second);
        }
    }

    fn layout(
        &mut self,
        state: &mut Self::State,
        pass: &mut LayoutPass,
        constraints: Constraints,
    ) -> Size {
        state.0.set(state.0.get() + 1);
        let mut max_size = Size::ZERO;
        for index in 0..pass.child_count() {
            let child = pass.child(index);
            let measured = pass.measure(child, constraints);
            pass.place(child, Point::ZERO);
            max_size.width = max_size.width.max(measured.width);
            max_size.height = max_size.height.max(measured.height);
        }
        constraints.constrain(max_size)
    }
}

struct ExternalSwatch {
    color: Color,
    on_press: Action<usize>,
}

impl Element for ExternalSwatch {
    type State = bool;

    fn mount(&mut self, scope: &mut MountScope) -> Self::State {
        scope.request_focus();
        false
    }

    fn update(&mut self, _state: &mut Self::State, previous: &Self, scope: &mut UpdateScope) {
        if self.color != previous.color {
            scope.mark_paint_dirty();
            scope.request_focus_for(scope.id());
            scope.clear_focus();
        }
    }

    fn layout(
        &mut self,
        _state: &mut Self::State,
        _pass: &mut LayoutPass,
        constraints: Constraints,
    ) -> Size {
        constraints.constrain(Size::new(48.0, 24.0))
    }

    fn hit_test(&self, _state: &Self::State, size: Size, local_point: Point) -> bool {
        Rect::new(Point::ZERO, size).contains(local_point)
    }

    fn event(
        &self,
        pressed: &mut Self::State,
        event: &InputEvent,
        dispatch: &mut EventDispatch,
    ) -> Propagation {
        if dispatch.phase() != EventPhase::Target {
            return Propagation::Continue;
        }
        if let InputEvent::Pointer {
            id,
            kind: PointerKind::Down(PointerButton::Primary),
            ..
        } = event
        {
            *pressed = true;
            dispatch.window().set_cursor(CursorIcon::Pointer);
            let _ = dispatch.app().window_count();
            dispatch.request_focus_for(dispatch.id());
            dispatch.clear_focus();
            dispatch.request_focus();
            dispatch.capture_pointer(*id);
            dispatch.trigger(&self.on_press, 1);
            dispatch.mark_paint_dirty();
            return Propagation::Stop;
        }
        Propagation::Continue
    }

    fn paint(&self, _state: &Self::State, canvas: &mut Canvas, size: Size) {
        canvas.fill_rect(Rect::new(Point::ZERO, size), self.color);
    }
}

struct ChildBadge {
    count: usize,
    local_only: NonCloneLocalToken,
}

impl View for ChildBadge {
    fn build(&self, scope: &BuildScope<Self>) -> impl IntoElement {
        let _ = (self.count, self.local_only.0.get());
        ExternalSwatch {
            color: Color::WHITE,
            on_press: scope.action(|this, view_scope, delta| {
                this.count += delta;
                let _ = view_scope.window().set_title("Updated");
                let _ = view_scope
                    .app()
                    .open_window(WindowOptions::new("Inspector"), |_| ChildBadge {
                        count: 0,
                        local_only: NonCloneLocalToken(Rc::new(Cell::new(0))),
                    });
                Rebuild::This
            }),
        }
    }
}

struct RootDashboard {
    clicks: usize,
    local_only: NonCloneLocalToken,
}

impl View for RootDashboard {
    fn build(&self, scope: &BuildScope<Self>) -> impl IntoElement {
        let count = self.clicks + self.local_only.0.get();
        let swatch = ExternalSwatch {
            color: Color::BLACK,
            on_press: scope.action(|this, _, delta| {
                this.clicks += delta;
                Rebuild::This
            }),
        }
        .key("primary-swatch");

        let badge = scope.child_view_with(
            "badge",
            move |_| ChildBadge {
                count,
                local_only: NonCloneLocalToken(Rc::new(Cell::new(0))),
            },
            move |child, _| {
                child.count = count;
                Rebuild::This
            },
        );

        ExternalStack::new(swatch, badge)
    }
}

fn _verify_sequential_borrows(scope: &mut ViewScope<RootDashboard>, app: &mut AppScope) {
    let _ = scope.window().title();
    let dispatcher = scope.app().dispatcher();
    let handle = scope.handle();
    let _ = handle.post_update(|this, inner_scope| {
        this.clicks += 1;
        inner_scope.window().focus_window();
        Rebuild::This
    });
    let _ = dispatcher.post(|inner_app| {
        if inner_app.window_count() == 0 {
            inner_app.quit();
        }
    });
    let _ = app.window_count();
}

#[test]
fn authoring_handles_and_key_contracts() {
    assert_send_sync_static::<Dispatcher>();
    assert_send_sync_static::<ViewHandle<RootDashboard>>();
    assert_send_sync_static::<ViewHandle<ChildBadge>>();
    assert_std_error_send_sync::<PostError>();
    assert_std_error_send_sync::<RunError>();
    assert_std_error_send_sync::<OpenWindowError>();
    assert_std_error_send_sync::<WindowRequestError>();

    let static_key = Key::from("row-42");
    let owned_key = Key::from(String::from("row-42"));
    assert_eq!(static_key, owned_key);

    let hash_of = |key: &Key| {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        hasher.finish()
    };
    assert_eq!(hash_of(&static_key), hash_of(&owned_key));
}
