//! Stateful component composition boundaries, typed single-target actions, and weak async handles.
//!
//! A [`View`] stores domain state in ordinary Rust fields (including `!Send` / `!Clone` types such
//! as [`std::rc::Rc`]) and builds an [`IntoElement`] tree. Internally, a mounted `View` is hosted
//! by a standard [`Element`] implementation that defaults to pointer hit-test pass-through.

use std::any::Any;
use std::marker::PhantomData;
use std::rc::Rc;

use crate::application::{AppScope, Dispatcher, PostError};
use crate::element::{
    ChildReconciler, Element, ElementExt, ElementId, IntoElement, Key, MountScope, UnmountScope,
    UpdateScope,
};
use crate::layout::{Constraints, LayoutPass, Point, Size};
use crate::window::{WindowId, WindowScope};

/// Explicit rebuild intent returned from [`View`] action and update callbacks.
///
/// `None` = Do nothing
/// `This` = Rebuild this view.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rebuild {
    None,
    This,
}

/// Stateful declarative composition unit built from [`Element`]s.
pub trait View: Sized + 'static {
    /// Builds the current child declaration.
    ///
    /// The framework normalizes the returned [`IntoElement`] immediately while `self` and `scope`
    /// are borrowed, retaining only owned descriptor state.
    fn build(&self, scope: &BuildScope<Self>) -> impl IntoElement;
}

pub(crate) type ErasedActionFn = dyn Fn(&mut dyn Any, ViewScope<'_, ()>, Box<dyn Any>) -> Rebuild;

/// Single-target typed action handle bound to a specific mounted [`View`] identity.
pub struct Action<D: 'static> {
    pub(crate) window: WindowId,
    pub(crate) owner: ElementId,
    pub(crate) callback: Rc<ErasedActionFn>,
    marker: PhantomData<fn(D)>,
}

impl<D: 'static> Clone for Action<D> {
    fn clone(&self) -> Self {
        Self {
            window: self.window,
            owner: self.owner,
            callback: Rc::clone(&self.callback),
            marker: PhantomData,
        }
    }
}

/// Pure construction scope passed to [`View::build`].
///
/// Carries no borrow lifetime parameter so declarations returned from [`Self::child_view`] and
/// [`Self::child_view_with`] are `'static` and can be stored directly inside downstream container
/// elements.
pub struct BuildScope<V: View> {
    window: WindowId,
    id: ElementId,
    marker: PhantomData<fn(&mut V)>,
}

impl<V: View> BuildScope<V> {
    pub(crate) fn new(window: WindowId, id: ElementId) -> Self {
        Self {
            window,
            id,
            marker: PhantomData,
        }
    }

    pub fn id(&self) -> ElementId {
        self.id
    }

    /// Binds a typed single-target callback taking `&mut V` and owned payload `D`.
    pub fn action<D: 'static>(
        &self,
        handler: impl Fn(&mut V, &mut ViewScope<V>, D) -> Rebuild + 'static,
    ) -> Action<D> {
        let window = self.window;
        let owner = self.id;
        let callback: Rc<ErasedActionFn> = Rc::new(move |any_view, erased_scope, any_data| {
            let view = any_view
                .downcast_mut::<V>()
                .expect("action owner slot preserves its concrete View type");
            let data = *any_data
                .downcast::<D>()
                .expect("typed Action<D> preserves its payload type");
            let mut scope = erased_scope.cast::<V>();

            handler(view, &mut scope, data)
        });

        Action {
            window,
            owner,
            callback,
            marker: PhantomData,
        }
    }

    /// Declares a keyed child [`View`].
    ///
    /// `create` runs only when mounting a new identity; compatible retained instances discard `create`.
    pub fn child_view<C: View>(
        &self,
        key: impl Into<Key>,
        create: impl FnOnce(&mut ViewScope<C>) -> C + 'static,
    ) -> impl IntoElement + 'static {
        ViewNode::<C>::new(create, None).key(key)
    }

    /// Declares and configures a keyed child [`View`].
    ///
    /// New instances run `create` followed by `configure`; retained instances discard `create` and
    /// run `configure`, rebuilding the child when `configure` returns [`Rebuild::This`].
    pub fn child_view_with<C: View>(
        &self,
        key: impl Into<Key>,
        create: impl FnOnce(&mut ViewScope<C>) -> C + 'static,
        configure: impl FnOnce(&mut C, &mut ViewScope<C>) -> Rebuild + 'static,
    ) -> impl IntoElement + 'static {
        ViewNode::<C>::new(create, Some(Box::new(configure))).key(key)
    }
}

/// Mutable capability scope available during [`View`] creation, configuration, actions, and
/// [`ViewHandle::post_update`] callbacks.
pub struct ViewScope<'a, V = ()> {
    id: ElementId,
    window: WindowId,
    app: AppScope<'a>,
    focus_requests: &'a mut Vec<Option<ElementId>>,
    marker: PhantomData<fn(&mut V)>,
}

impl<'a, V> ViewScope<'a, V> {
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
            marker: PhantomData,
        }
    }

    pub(crate) fn cast<U>(self) -> ViewScope<'a, U> {
        ViewScope {
            id: self.id,
            window: self.window,
            app: self.app,
            focus_requests: self.focus_requests,
            marker: PhantomData,
        }
    }

    pub fn id(&self) -> ElementId {
        self.id
    }

    /// Borrows short-lived control over the hosting window.
    pub fn window(&mut self) -> WindowScope<'_> {
        self.app.window_unchecked(self.window)
    }

    /// Borrows short-lived control over application services and other windows.
    pub fn app(&mut self) -> AppScope<'_> {
        self.app.reborrow()
    }

    /// Requests keyboard focus for `target` within the current window once layout completes.
    pub fn request_focus(&mut self, target: ElementId) {
        self.focus_requests.push(Some(target));
    }

    /// Clears keyboard focus in the current window once layout completes.
    pub fn clear_focus(&mut self) {
        self.focus_requests.push(None);
    }
}

impl<V: View> ViewScope<'_, V> {
    /// Creates a thread-safe weak handle targeting this mounted `View` instance.
    pub fn handle(&self) -> ViewHandle<V> {
        ViewHandle {
            window: self.window,
            element: self.id,
            dispatcher: self.app.dispatcher(),
            marker: PhantomData,
        }
    }
}

/// Thread-safe (`Clone + Send + Sync + 'static`) weak handle to a mounted [`View`].
///
/// Works even when `V` itself is `!Send`, `!Sync`, and `!Clone`.
pub struct ViewHandle<V: View> {
    pub(crate) window: WindowId,
    pub(crate) element: ElementId,
    pub(crate) dispatcher: Dispatcher,
    marker: PhantomData<fn(&mut V)>,
}

impl<V: View> Clone for ViewHandle<V> {
    fn clone(&self) -> Self {
        Self {
            window: self.window,
            element: self.element,
            dispatcher: self.dispatcher.clone(),
            marker: PhantomData,
        }
    }
}

impl<V: View> ViewHandle<V> {
    /// Enqueues a mutation closure onto the application's single-commit mailbox.
    ///
    /// `Ok(())` confirms only that the active mailbox accepted the closure. If the target window
    /// or `View` identity has been closed or unmounted by the time the turn executes, the update
    /// is silently discarded on the UI thread.
    pub fn post_update(
        &self,
        update: impl FnOnce(&mut V, &mut ViewScope<V>) -> Rebuild + Send + 'static,
    ) -> Result<(), PostError> {
        self.dispatcher.post_node_update(
            self.window,
            self.element,
            move |any_view, erased_scope| {
                let view = any_view
                    .downcast_mut::<V>()
                    .expect("verified live View slot preserves its concrete View type");
                let mut scope = erased_scope.cast::<V>();
                update(view, &mut scope)
            },
        )
    }
}

type CreateFn<V> = Box<dyn FnOnce(&mut ViewScope<V>) -> V>;
type ConfigureFn<V> = Box<dyn FnOnce(&mut V, &mut ViewScope<V>) -> Rebuild>;

/// Standard [`Element`] adapter hosting a [`View`] boundary without special tree privileges.
pub(crate) struct ViewNode<V: View> {
    create: Option<CreateFn<V>>,
    configure: Option<ConfigureFn<V>>,
}

impl<V: View> ViewNode<V> {
    pub(crate) fn new(
        create: impl FnOnce(&mut ViewScope<V>) -> V + 'static,
        configure: Option<ConfigureFn<V>>,
    ) -> Self {
        Self {
            create: Some(Box::new(create)),
            configure,
        }
    }
}

impl<V: View> Element for ViewNode<V> {
    type State = V;

    fn mount(&mut self, scope: &mut MountScope) -> Self::State {
        let create = self
            .create
            .take()
            .expect("ViewNode factory must be consumed once on mount");
        let mut view_scope = scope.view_scope::<V>();
        let mut state = create(&mut view_scope);
        if let Some(configure) = self.configure.take() {
            let _ = configure(&mut state, &mut view_scope);
        }
        state
    }

    fn update(&mut self, state: &mut Self::State, _previous: &Self, scope: &mut UpdateScope) {
        self.create = None;
        if let Some(configure) = self.configure.take() {
            let rebuild = {
                let mut view_scope = scope.view_scope::<V>();
                configure(state, &mut view_scope)
            };
            if rebuild == Rebuild::This {
                scope.mark_reconcile_dirty();
            }
        }
    }

    fn reconcile(&mut self, state: &mut Self::State, children: &mut ChildReconciler) {
        let build_scope = BuildScope::new(children.window_id(), children.parent_id());
        let declaration = state.build(&build_scope);
        let _ = children.push(declaration);
    }

    fn layout(
        &mut self,
        _state: &mut Self::State,
        pass: &mut LayoutPass,
        constraints: Constraints,
    ) -> Size {
        if pass.child_count() == 1 {
            let child = pass.child(0);
            let size = pass.measure(child, constraints);
            pass.place(child, Point::ZERO);
            constraints.constrain(size)
        } else {
            constraints.min()
        }
    }

    fn unmount(&mut self, _state: &mut Self::State, _scope: &mut UnmountScope) {}
}
