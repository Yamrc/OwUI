//! Headless runtime contract tests for `Session` batch settlement, resource teardown order,
//! reconciliation, spatial projection, scene culling, and input/focus state machines.

use std::cell::{Cell, RefCell};
use std::error::Error;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::*;
use crate::application::PostError;
use crate::color::Color;
use crate::element::{
    ChildReconciler, Element, ElementExt, ElementId, IntoElement, MountScope, UnmountScope,
    UpdateScope,
};
use crate::input::{
    CursorIcon, EventDispatch, EventPhase, InputEvent, KeyCode, Modifiers, PointerButton,
    PointerId, PointerKind, Propagation, ScrollDelta,
};
use crate::layout::{Constraints, LayoutPass, Point, Rect, Size};
use crate::platform::{PlatformLoop, PlatformWindow, PlatformWindowEvent, SurfaceMetrics};
use crate::scene::{Canvas, Primitive, Scene};
use crate::view::{Action, BuildScope, Rebuild, View};
use crate::window::{OpenWindowError, WindowId, WindowOptions, WindowRequestError};

struct NoopWake;

impl WakeSink for NoopWake {
    fn wake(&self) {}
}

struct DropToken {
    label: String,
    log: Rc<RefCell<Vec<String>>>,
}

impl Drop for DropToken {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.label.clone());
    }
}

struct HeadlessWindow {
    // Presentation surface must drop before native window handle.
    _surface_drop: DropToken,
    _window_drop: DropToken,
    initial_metrics: SurfaceMetrics,
    log: Rc<RefCell<Vec<String>>>,
    tag: String,
}

impl PlatformWindow for HeadlessWindow {
    fn initial_metrics(&self) -> SurfaceMetrics {
        self.initial_metrics
    }

    fn set_title(&mut self, _: &str) -> Result<(), WindowRequestError> {
        Ok(())
    }

    fn request_surface_size(
        &mut self,
        _: Size,
    ) -> Result<Option<SurfaceMetrics>, WindowRequestError> {
        Ok(None)
    }

    fn set_visible(&mut self, _: bool) {}
    fn set_minimized(&mut self, _: bool) {}
    fn set_maximized(&mut self, _: bool) {}
    fn focus_window(&mut self) {}

    fn set_cursor(&mut self, cursor: CursorIcon) {
        self.log
            .borrow_mut()
            .push(format!("{}:cursor:{cursor:?}", self.tag));
    }

    fn set_cursor_visible(&mut self, _: bool) {}

    fn set_ime_allowed(&mut self, _: bool) -> Result<(), WindowRequestError> {
        Ok(())
    }

    fn set_ime_cursor_area(&mut self, _: Rect) {}
    fn request_redraw(&mut self) {}

    fn present(
        &mut self,
        metrics: SurfaceMetrics,
        _: &Scene,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        assert!(metrics.is_drawable(), "zero-sized surface must not present");
        self.log.borrow_mut().push(format!("{}:present", self.tag));
        Ok(())
    }
}

#[derive(Default)]
struct HeadlessPlatform {
    log: Rc<RefCell<Vec<String>>>,
    next_id: usize,
}

impl PlatformLoop for HeadlessPlatform {
    fn create_window(
        &mut self,
        options: &WindowOptions,
    ) -> Result<Box<dyn PlatformWindow>, OpenWindowError> {
        let tag = format!("w{}", self.next_id);
        self.next_id += 1;
        let initial_metrics = SurfaceMetrics::try_new(
            options.logical_size.width.round() as u32,
            options.logical_size.height.round() as u32,
            1.0,
        )
        .ok_or_else(|| OpenWindowError::InvalidSize)?;

        Ok(Box::new(HeadlessWindow {
            _surface_drop: DropToken {
                label: format!("{tag}:drop_surface"),
                log: self.log.clone(),
            },
            _window_drop: DropToken {
                label: format!("{tag}:drop_window"),
                log: self.log.clone(),
            },
            initial_metrics,
            log: self.log.clone(),
            tag,
        }))
    }
}

struct Harness {
    session: Session,
    platform: HeadlessPlatform,
    now: Instant,
}

impl Harness {
    fn boot(
        startup: impl FnOnce(&mut AppScope) -> Result<(), Box<dyn Error + Send + Sync>> + 'static,
    ) -> Self {
        Self::boot_with_log(Rc::new(RefCell::new(Vec::new())), startup)
    }

    fn boot_with_log(
        log: Rc<RefCell<Vec<String>>>,
        startup: impl FnOnce(&mut AppScope) -> Result<(), Box<dyn Error + Send + Sync>> + 'static,
    ) -> Self {
        let now = Instant::now();
        let mut platform = HeadlessPlatform { log, next_id: 0 };
        let mut session = Session::new(Arc::new(NoopWake), now, startup);
        session.run_startup_if_needed(&mut platform, now);
        Self {
            session,
            platform,
            now,
        }
    }

    fn drain_mailbox(&mut self) {
        self.session
            .drain_mailbox_batch(&mut self.platform, self.now);
    }

    fn event(&mut self, win: WindowId, ev: PlatformWindowEvent) {
        self.session
            .handle_window_event(&mut self.platform, self.now, win, ev);
    }

    fn input(&mut self, win: WindowId, ev: InputEvent) {
        self.event(win, PlatformWindowEvent::Input(ev));
    }

    fn pointer(&mut self, win: WindowId, kind: PointerKind, x: f32, y: f32) {
        self.input(
            win,
            InputEvent::Pointer {
                id: PointerId(1),
                kind,
                position: Point::new(x, y),
                modifiers: Modifiers::empty(),
            },
        );
    }

    fn redraw(&mut self, win: WindowId) {
        self.event(win, PlatformWindowEvent::RedrawRequested);
    }

    fn scene(&mut self, win: WindowId) -> &Scene {
        self.session
            .contents
            .get_mut(win.slot)
            .unwrap()
            .prepare_scene()
    }
}

type ChildBuilder = Box<dyn FnOnce(&mut ChildReconciler) -> ElementId>;

struct Column {
    children: Vec<ChildBuilder>,
    offset: Point,
    clip: bool,
}

impl Column {
    fn new() -> Self {
        Self {
            children: Vec::new(),
            offset: Point::ZERO,
            clip: false,
        }
    }

    fn child(mut self, elem: impl IntoElement + 'static) -> Self {
        self.children.push(Box::new(move |r| r.push(elem)));
        self
    }

    fn scroll(mut self, offset: Point, clip: bool) -> Self {
        self.offset = offset;
        self.clip = clip;
        self
    }
}

impl Element for Column {
    type State = ();

    fn mount(&mut self, _: &mut MountScope) {}

    fn update(&mut self, _: &mut (), prev: &Self, scope: &mut UpdateScope) {
        scope.mark_reconcile_dirty();
        if self.offset != prev.offset || self.clip != prev.clip {
            scope.mark_layout_dirty();
        }
    }

    fn reconcile(&mut self, _: &mut (), children: &mut ChildReconciler) {
        for build in self.children.drain(..) {
            let _ = build(children);
        }
    }

    fn layout(&mut self, _: &mut (), pass: &mut LayoutPass, c: Constraints) -> Size {
        pass.set_content_offset(self.offset);
        pass.set_clip_children(self.clip);
        let loose = Constraints::loose(Size::new(c.max().width, f32::INFINITY));
        let (mut y, mut w) = (0.0, 0.0_f32);
        for i in 0..pass.child_count() {
            let cid = pass.child(i);
            let sz = pass.measure(cid, loose);
            pass.place(cid, Point::new(0.0, y));
            y += sz.height;
            w = w.max(sz.width);
        }
        c.constrain(Size::new(w, y))
    }
}

#[derive(Default)]
struct Counters {
    mounts: Cell<usize>,
    layouts: Cell<usize>,
    paints: Cell<usize>,
}

struct ProbeLeaf {
    tag: &'static str,
    size: Size,
    color: Color,
    counters: Rc<Counters>,
    log: Rc<RefCell<Vec<String>>>,
}

impl Element for ProbeLeaf {
    type State = &'static str;

    fn mount(&mut self, _: &mut MountScope) -> &'static str {
        self.counters.mounts.set(self.counters.mounts.get() + 1);
        self.tag
    }

    fn update(&mut self, init: &mut &'static str, prev: &Self, scope: &mut UpdateScope) {
        self.log
            .borrow_mut()
            .push(format!("update:{init}->{}", self.tag));
        if self.size != prev.size {
            scope.mark_layout_dirty();
        }
        if self.color != prev.color {
            scope.mark_paint_dirty();
        }
    }

    fn layout(&mut self, _: &mut &'static str, _: &mut LayoutPass, c: Constraints) -> Size {
        self.counters.layouts.set(self.counters.layouts.get() + 1);
        c.constrain(self.size)
    }

    fn hit_test(&self, _: &&'static str, size: Size, pt: Point) -> bool {
        Rect::new(Point::ZERO, size).contains(pt)
    }

    fn event(
        &self,
        init: &mut &'static str,
        ev: &InputEvent,
        d: &mut EventDispatch,
    ) -> Propagation {
        if d.phase() == EventPhase::Target
            && let InputEvent::Pointer { id, kind, .. } = ev
        {
            match kind {
                PointerKind::Enter => self.log.borrow_mut().push(format!("enter:{init}")),
                PointerKind::Leave => self.log.borrow_mut().push(format!("leave:{init}")),
                PointerKind::Down(PointerButton::Primary) => {
                    d.capture_pointer(*id);
                    return Propagation::Stop;
                }
                PointerKind::Up(PointerButton::Primary) => {
                    self.log.borrow_mut().push(format!("up:{init}"));
                    return Propagation::Stop;
                }
                _ => {}
            }
        }
        Propagation::Continue
    }

    fn paint(&self, _: &&'static str, canvas: &mut Canvas, size: Size) {
        self.counters.paints.set(self.counters.paints.get() + 1);
        canvas.fill_rect(Rect::new(Point::ZERO, size), self.color);
    }

    fn unmount(&mut self, init: &mut &'static str, _: &mut UnmountScope) {
        self.log.borrow_mut().push(format!("unmount:{init}"));
    }
}

#[test]
fn batch_coalescing_same_batch_close_drop_order_and_zero_surface_guard() {
    struct RootView {
        value: usize,
        builds: Rc<Cell<usize>>,
        log: Rc<RefCell<Vec<String>>>,
    }

    impl View for RootView {
        fn build(&self, _: &BuildScope<Self>) -> impl IntoElement {
            self.builds.set(self.builds.get() + 1);
            Column::new()
        }
    }

    impl Drop for RootView {
        fn drop(&mut self) {
            self.log
                .borrow_mut()
                .push(format!("drop_view:{}", self.value));
        }
    }

    let log = Rc::new(RefCell::new(Vec::new()));
    let log_view = log.clone();
    let builds = Rc::new(Cell::new(0));
    let builds_init = builds.clone();
    let captured = Rc::new(RefCell::new(None));
    let captured_init = captured.clone();

    let mut h = Harness::boot_with_log(log.clone(), move |app| {
        let _w = app.open_window(WindowOptions::new("Primary"), move |s| {
            *captured_init.borrow_mut() = Some((s.window().id(), s.handle()));
            RootView {
                value: 0,
                builds: builds_init,
                log: log_view,
            }
        })?;
        Ok(())
    });
    let disp = h.session.app_state.dispatcher();
    assert_eq!(builds.get(), 1);
    let (win_a, handle) = captured.borrow().clone().unwrap();

    // 50 queued `post_update` items execute in order, while tree settlement runs once at batch end:
    for step in 1..=50 {
        handle
            .post_update(move |this, _| {
                this.value = step;
                Rebuild::This
            })
            .unwrap();
    }
    h.drain_mailbox();
    assert_eq!(builds.get(), 2);

    // 0x0 minimized surface skips `present` cleanly:
    h.event(
        win_a,
        PlatformWindowEvent::MetricsChanged(SurfaceMetrics::try_new(0, 0, 1.0).unwrap()),
    );
    h.redraw(win_a);
    assert!(!log.borrow().iter().any(|e| e == "w0:present"));

    // Same-batch `close_window` + replacement window revokes trailing targeted update on `win_a`:
    let win_b = Arc::new(Mutex::new(None));
    let win_b_out = win_b.clone();
    disp.post(move |app| {
        assert!(app.close_window(win_a));
        let wb = app
            .open_window_element(WindowOptions::new("Replacement"), |_| Column::new())
            .unwrap();
        *win_b_out.lock().unwrap() = Some(wb);
    })
    .unwrap();
    handle
        .post_update(|_, _| panic!("closed window must not run trailing same-batch post_update"))
        .unwrap();
    h.drain_mailbox();

    let events = log.borrow().clone();
    let p_view = events.iter().position(|e| e == "drop_view:50").unwrap();
    let p_surf = events.iter().position(|e| e == "w0:drop_surface").unwrap();
    let p_win = events.iter().position(|e| e == "w0:drop_window").unwrap();
    assert!(p_view < p_surf && p_surf < p_win);

    // Closing the last remaining window triggers auto-exit and seals the mailbox:
    let wb = win_b.lock().unwrap().unwrap();
    h.event(wb, PlatformWindowEvent::CloseRequested);
    assert_eq!(
        h.session.prepare_wait(&mut h.platform, h.now),
        WaitSchedule::Exit
    );
    assert_eq!(disp.post(|_| {}), Err(PostError::Closed));
}

#[test]
#[should_panic(expected = "belongs to a different window tree")]
fn cross_window_element_id_fail_stops_on_foreign_tree_domain() {
    struct BlankView;
    impl View for BlankView {
        fn build(&self, _: &BuildScope<Self>) -> impl IntoElement {
            Column::new()
        }
    }

    let foreign = Rc::new(Cell::new(None));
    let handle_b = Rc::new(RefCell::new(None));
    let (f_init, hb_init) = (foreign.clone(), handle_b.clone());

    let mut h = Harness::boot(move |app| {
        let _ = app.open_window(WindowOptions::new("A"), move |s| {
            f_init.set(Some(s.id()));
            BlankView
        })?;
        let _ = app.open_window(WindowOptions::new("B"), move |s| {
            *hb_init.borrow_mut() = Some(s.handle());
            BlankView
        })?;
        Ok(())
    });

    let id_a = foreign.get().unwrap();
    handle_b
        .borrow()
        .as_ref()
        .unwrap()
        .post_update(move |_, scope| {
            scope.request_focus(id_a);
            Rebuild::None
        })
        .unwrap();
    h.drain_mailbox();
}

#[test]
fn reconciliation_key_isolation_cache_discipline_and_replacement_order() {
    struct AltLeaf(Rc<RefCell<Vec<String>>>);
    impl Element for AltLeaf {
        type State = ();
        fn mount(&mut self, _: &mut MountScope) {
            self.0.borrow_mut().push("mount:alt".to_owned());
        }
        fn layout(&mut self, _: &mut (), _: &mut LayoutPass, c: Constraints) -> Size {
            c.constrain(Size::new(20.0, 20.0))
        }
    }

    struct TreeView {
        step: usize,
        ca: Rc<Counters>,
        cb: Rc<Counters>,
        cu: Rc<Counters>,
        log: Rc<RefCell<Vec<String>>>,
    }

    impl View for TreeView {
        fn build(&self, _: &BuildScope<Self>) -> impl IntoElement {
            let sz = Size::new(80.0, 24.0);
            match self.step {
                0 => Column::new()
                    .child(
                        ProbeLeaf {
                            tag: "a0",
                            size: sz,
                            color: Color::BLACK,
                            counters: self.ca.clone(),
                            log: self.log.clone(),
                        }
                        .key("a"),
                    )
                    .child(ProbeLeaf {
                        tag: "u0",
                        size: sz,
                        color: Color::WHITE,
                        counters: self.cu.clone(),
                        log: self.log.clone(),
                    })
                    .child(
                        ProbeLeaf {
                            tag: "b0",
                            size: sz,
                            color: Color::WHITE,
                            counters: self.cb.clone(),
                            log: self.log.clone(),
                        }
                        .key("b"),
                    ),
                1 => Column::new()
                    .child(ProbeLeaf {
                        tag: "u1",
                        size: sz,
                        color: Color::WHITE,
                        counters: self.cu.clone(),
                        log: self.log.clone(),
                    })
                    .child(
                        ProbeLeaf {
                            tag: "b1",
                            size: sz,
                            color: Color::WHITE,
                            counters: self.cb.clone(),
                            log: self.log.clone(),
                        }
                        .key("b"),
                    )
                    .child(
                        ProbeLeaf {
                            tag: "a1",
                            size: sz,
                            color: Color::rgb(1.0, 0.0, 0.0),
                            counters: self.ca.clone(),
                            log: self.log.clone(),
                        }
                        .key(String::from("a")),
                    ),
                _ => Column::new().child(AltLeaf(self.log.clone()).key("a")),
            }
        }
    }

    let (ca, cb, cu) = (
        Rc::new(Counters::default()),
        Rc::new(Counters::default()),
        Rc::new(Counters::default()),
    );
    let log = Rc::new(RefCell::new(Vec::new()));
    let captured = Rc::new(RefCell::new(None));
    let (ca0, cb0, cu0, log0, cap0) = (
        ca.clone(),
        cb.clone(),
        cu.clone(),
        log.clone(),
        captured.clone(),
    );

    let mut h = Harness::boot(move |app| {
        let _ = app.open_window(WindowOptions::new("Rec").size(200.0, 150.0), move |s| {
            *cap0.borrow_mut() = Some((s.window().id(), s.handle()));
            TreeView {
                step: 0,
                ca: ca0,
                cb: cb0,
                cu: cu0,
                log: log0,
            }
        })?;
        Ok(())
    });
    let (win, handle) = captured.borrow().clone().unwrap();
    h.redraw(win);

    handle
        .post_update(|t, _| {
            t.step = 1;
            Rebuild::This
        })
        .unwrap();
    h.drain_mailbox();
    h.redraw(win);

    // Owned `"a"` matched static `"a"`; unkeyed stayed isolated; clean siblings skipped layout & paint:
    assert_eq!(
        (ca.mounts.get(), cb.mounts.get(), cu.mounts.get()),
        (1, 1, 1)
    );
    assert_eq!(
        (ca.layouts.get(), cb.layouts.get(), cu.layouts.get()),
        (1, 1, 1)
    );
    assert_eq!(
        (ca.paints.get(), cb.paints.get(), cu.paints.get()),
        (2, 1, 1)
    );
    assert!(log.borrow().contains(&"update:u0->u1".to_owned()));

    log.borrow_mut().clear();
    handle
        .post_update(|t, _| {
            t.step = 2;
            Rebuild::This
        })
        .unwrap();
    h.drain_mailbox();
    let ev = log.borrow().clone();
    assert!(
        ev.iter().position(|e| e == "unmount:a0").unwrap()
            < ev.iter().position(|e| e == "mount:alt").unwrap()
    );
}

#[test]
#[should_panic(expected = "duplicate sibling Key")]
fn duplicate_sibling_key_panics_immediately() {
    let _ = Harness::boot(|app| {
        let c = Rc::new(Counters::default());
        let l = Rc::new(RefCell::new(Vec::new()));
        let _ = app.open_window_element(WindowOptions::new("Dup"), move |_| {
            Column::new()
                .child(
                    ProbeLeaf {
                        tag: "x",
                        size: Size::new(10.0, 10.0),
                        color: Color::WHITE,
                        counters: c.clone(),
                        log: l.clone(),
                    }
                    .key("dup"),
                )
                .child(
                    ProbeLeaf {
                        tag: "y",
                        size: Size::new(10.0, 10.0),
                        color: Color::WHITE,
                        counters: c,
                        log: l,
                    }
                    .key(String::from("dup")),
                )
        })?;
        Ok(())
    });
}

#[test]
fn paint_free_scroll_culls_offscreen_batches_and_preserves_capture_until_release() {
    struct OverflowTextRow;
    impl Element for OverflowTextRow {
        type State = ();
        fn mount(&mut self, _: &mut MountScope) {}
        fn layout(&mut self, _: &mut (), _: &mut LayoutPass, c: Constraints) -> Size {
            c.constrain(Size::new(80.0, 10.0))
        }
        fn paint(&self, _: &(), canvas: &mut Canvas, _: Size) {
            canvas.draw_text(Point::ZERO, "Overflow", Color::WHITE);
        }
    }

    struct Scroller {
        c0: Rc<Counters>,
        c1: Rc<Counters>,
        log: Rc<RefCell<Vec<String>>>,
    }

    impl Element for Scroller {
        type State = Option<(ElementId, ElementId)>;
        fn mount(&mut self, _: &mut MountScope) -> Self::State {
            None
        }
        fn reconcile(&mut self, st: &mut Self::State, children: &mut ChildReconciler) {
            if let Some((a, b)) = *st {
                children.keep(a);
                children.keep(b);
            } else {
                let a = children.push(ProbeLeaf {
                    tag: "r0",
                    size: Size::new(100.0, 40.0),
                    color: Color::WHITE,
                    counters: self.c0.clone(),
                    log: self.log.clone(),
                });
                let b = children.push(ProbeLeaf {
                    tag: "r1",
                    size: Size::new(100.0, 40.0),
                    color: Color::BLACK,
                    counters: self.c1.clone(),
                    log: self.log.clone(),
                });
                *st = Some((a, b));
            }
        }
        fn layout(&mut self, _: &mut Self::State, pass: &mut LayoutPass, c: Constraints) -> Size {
            pass.set_clip_children(true);
            for i in 0..2 {
                let cid = pass.child(i);
                let _ = pass.measure(cid, Constraints::tight(Size::new(100.0, 40.0)));
                pass.place(cid, Point::new(0.0, (i as f32) * 40.0));
            }
            c.constrain(Size::new(100.0, 40.0))
        }
        fn event(
            &self,
            _: &mut Self::State,
            ev: &InputEvent,
            d: &mut EventDispatch,
        ) -> Propagation {
            if d.phase() == EventPhase::Capture
                && let InputEvent::Scroll {
                    delta: ScrollDelta::Pixels(offset),
                    ..
                } = ev
            {
                d.set_content_offset(*offset);
            }
            Propagation::Continue
        }
    }

    let (c0, c1) = (Rc::new(Counters::default()), Rc::new(Counters::default()));
    let log = Rc::new(RefCell::new(Vec::new()));
    let wins = Rc::new(Cell::new(None));
    let (c0i, c1i, logi, wi) = (c0.clone(), c1.clone(), log.clone(), wins.clone());

    let mut h = Harness::boot(move |app| {
        let ws =
            app.open_window_element(WindowOptions::new("Scroll").size(100.0, 40.0), move |_| {
                Scroller {
                    c0: c0i,
                    c1: c1i,
                    log: logi,
                }
            })?;
        // Unclipped viewport scrolled by -14px: 10px layout box is above y=0, but ~18px glyph bounds
        // still intersect [0, 40), whereas trailing leaf at y=66 is culled.
        let wc = app.open_window_element(WindowOptions::new("Cull").size(100.0, 40.0), |_| {
            Column::new()
                .scroll(Point::new(0.0, -14.0), false)
                .child(OverflowTextRow)
                .child(Column::new())
                .child(ProbeLeaf {
                    tag: "far",
                    size: Size::new(50.0, 80.0),
                    color: Color::WHITE,
                    counters: Rc::new(Counters::default()),
                    log: Rc::new(RefCell::new(Vec::new())),
                })
                .child(ProbeLeaf {
                    tag: "culled",
                    size: Size::new(50.0, 20.0),
                    color: Color::BLACK,
                    counters: Rc::new(Counters::default()),
                    log: Rc::new(RefCell::new(Vec::new())),
                })
        })?;
        wi.set(Some((ws, wc)));
        Ok(())
    });
    let (ws, wc) = wins.get().unwrap();

    // Overflowing text remains visible while off-viewport trailing batch is culled:
    let cull_groups = h.scene(wc).groups();
    assert!(matches!(
        cull_groups[0].primitives[0],
        Primitive::Text { .. }
    ));
    assert!(cull_groups.iter().all(|g| g.window_origin.y < 40.0));

    // Capture `r0`, scroll `(0, -40)`: 0 extra layout/paint, `r0` culled, capture shields `r1` until `Up`:
    h.redraw(ws);
    h.pointer(ws, PointerKind::Move, 10.0, 10.0);
    h.pointer(ws, PointerKind::Down(PointerButton::Primary), 10.0, 10.0);
    h.input(
        ws,
        InputEvent::Scroll {
            position: Point::new(10.0, 10.0),
            delta: ScrollDelta::Pixels(Point::new(0.0, -40.0)),
            modifiers: Modifiers::empty(),
        },
    );
    assert!(!log.borrow().contains(&"enter:r1".to_owned()));

    let groups = h.scene(ws).groups();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].window_origin, Point::ZERO);
    assert_eq!((c0.layouts.get(), c1.layouts.get()), (1, 1));
    assert_eq!((c0.paints.get(), c1.paints.get()), (1, 1));

    h.pointer(ws, PointerKind::Up(PointerButton::Primary), 10.0, 10.0);
    assert!(log.borrow().contains(&"up:r0".to_owned()));
    assert!(log.borrow().contains(&"enter:r1".to_owned()));
}

#[test]
fn pre_redraw_clickthrough_direct_focus_switch_and_hover_oscillation_quiescence() {
    struct OverlayStack {
        base: Option<EdgeTarget>,
        shield: Option<Shield>,
    }
    impl Element for OverlayStack {
        type State = ();
        fn mount(&mut self, _: &mut MountScope) {}
        fn reconcile(&mut self, _: &mut (), children: &mut ChildReconciler) {
            if let Some(b) = self.base.take() {
                children.push(b);
            }
            if let Some(s) = self.shield.take() {
                children.push(s);
            }
        }
        fn layout(&mut self, _: &mut (), pass: &mut LayoutPass, c: Constraints) -> Size {
            for i in 0..pass.child_count() {
                let cid = pass.child(i);
                let _ = pass.measure(cid, Constraints::loose(Size::new(100.0, 40.0)));
                pass.place(cid, Point::new(if i == 0 { 0.1 } else { 0.0 }, 0.0));
            }
            c.constrain(Size::new(100.0, 40.0))
        }
    }

    struct Shield(Action<()>);
    impl Element for Shield {
        type State = ();
        fn mount(&mut self, _: &mut MountScope) {}
        fn layout(&mut self, _: &mut (), _: &mut LayoutPass, c: Constraints) -> Size {
            c.max()
        }
        fn hit_test(&self, _: &(), size: Size, pt: Point) -> bool {
            Rect::new(Point::ZERO, size).contains(pt)
        }
        fn event(&self, _: &mut (), ev: &InputEvent, d: &mut EventDispatch) -> Propagation {
            if d.phase() == EventPhase::Target
                && matches!(
                    ev,
                    InputEvent::Pointer {
                        kind: PointerKind::Down(PointerButton::Primary),
                        ..
                    }
                )
            {
                d.trigger(&self.0, ());
                return Propagation::Stop;
            }
            Propagation::Continue
        }
    }

    struct EdgeTarget(Rc<Cell<usize>>);
    impl Element for EdgeTarget {
        type State = bool;
        fn mount(&mut self, _: &mut MountScope) -> bool {
            false
        }
        fn layout(&mut self, _: &mut bool, _: &mut LayoutPass, c: Constraints) -> Size {
            c.constrain(Size::new(0.3, 30.0))
        }
        fn hit_test(&self, _: &bool, size: Size, pt: Point) -> bool {
            Rect::new(Point::ZERO, size).contains(pt)
        }
        fn event(&self, armed: &mut bool, ev: &InputEvent, d: &mut EventDispatch) -> Propagation {
            if d.phase() == EventPhase::Target
                && let InputEvent::Pointer { id, kind, .. } = ev
            {
                match kind {
                    PointerKind::Down(PointerButton::Primary) => {
                        *armed = true;
                        d.window().set_cursor(CursorIcon::Default);
                        d.window().set_cursor(CursorIcon::Pointer);
                        d.capture_pointer(*id);
                        return Propagation::Stop;
                    }
                    PointerKind::Up(PointerButton::Primary) => {
                        d.release_pointer(*id);
                        if *armed
                            && d.local_position().is_some_and(|lp| {
                                Rect::new(Point::ZERO, Size::new(0.3, 30.0)).contains(lp)
                            })
                        {
                            self.0.set(self.0.get() + 1);
                        }
                        *armed = false;
                        return Propagation::Stop;
                    }
                    _ => {}
                }
            }
            Propagation::Continue
        }
    }

    struct OverlayApp {
        modal: bool,
        hits: Rc<Cell<usize>>,
    }
    impl View for OverlayApp {
        fn build(&self, scope: &BuildScope<Self>) -> impl IntoElement {
            OverlayStack {
                base: Some(EdgeTarget(self.hits.clone())),
                shield: self.modal.then(|| {
                    Shield(scope.action(|this, _, ()| {
                        this.modal = false;
                        Rebuild::This
                    }))
                }),
            }
        }
    }

    struct Field {
        buf: Rc<RefCell<String>>,
        next: Rc<Cell<Option<ElementId>>>,
        slot: Rc<Cell<Option<ElementId>>>,
        auto_focus: bool,
    }
    impl Element for Field {
        type State = ();
        fn mount(&mut self, scope: &mut MountScope) {
            self.slot.set(Some(scope.id()));
            if self.auto_focus {
                scope.request_focus();
            }
        }
        fn layout(&mut self, _: &mut (), _: &mut LayoutPass, c: Constraints) -> Size {
            c.constrain(Size::new(60.0, 20.0))
        }
        fn event(&self, _: &mut (), ev: &InputEvent, d: &mut EventDispatch) -> Propagation {
            if d.phase() != EventPhase::Target {
                return Propagation::Continue;
            }
            match ev {
                InputEvent::Key {
                    code: KeyCode::Tab,
                    pressed: true,
                    ..
                } => {
                    if let Some(t) = self.next.get() {
                        d.request_focus_for(t);
                    }
                    Propagation::Stop
                }
                InputEvent::Key {
                    code: KeyCode::Escape,
                    pressed: true,
                    ..
                } => {
                    d.clear_focus();
                    Propagation::Stop
                }
                InputEvent::Key {
                    pressed: true,
                    text: Some(s),
                    ..
                }
                | InputEvent::Text(s) => {
                    self.buf.borrow_mut().push_str(s);
                    Propagation::Stop
                }
                _ => Propagation::Continue,
            }
        }
    }

    struct HoverOscillator;
    impl Element for HoverOscillator {
        type State = bool;
        fn mount(&mut self, _: &mut MountScope) -> bool {
            false
        }
        fn layout(&mut self, small: &mut bool, _: &mut LayoutPass, c: Constraints) -> Size {
            let s = if *small { 10.0 } else { 100.0 };
            c.constrain(Size::new(s, s))
        }
        fn hit_test(&self, _: &bool, size: Size, pt: Point) -> bool {
            Rect::new(Point::ZERO, size).contains(pt)
        }
        fn event(&self, small: &mut bool, ev: &InputEvent, d: &mut EventDispatch) -> Propagation {
            if let InputEvent::Pointer {
                kind: kind @ (PointerKind::Enter | PointerKind::Leave),
                ..
            } = ev
            {
                *small = matches!(kind, PointerKind::Enter);
                d.mark_layout_dirty();
            }
            Propagation::Continue
        }
    }

    let hits = Rc::new(Cell::new(0));
    let buf_b = Rc::new(RefCell::new(String::new()));
    let wins = Rc::new(Cell::new(None));
    let (hi, bbi, wi) = (hits.clone(), buf_b.clone(), wins.clone());

    let mut h = Harness::boot(move |app| {
        let wm = app.open_window(WindowOptions::new("Modal").size(100.0, 40.0), move |_| {
            OverlayApp {
                modal: true,
                hits: hi,
            }
        })?;
        let (ia, ib) = (Rc::new(Cell::new(None)), Rc::new(Cell::new(None)));
        let wf =
            app.open_window_element(WindowOptions::new("Focus").size(100.0, 60.0), move |_| {
                Column::new()
                    .child(Field {
                        buf: Rc::new(RefCell::new(String::new())),
                        next: ib.clone(),
                        slot: ia.clone(),
                        auto_focus: true,
                    })
                    .child(Field {
                        buf: bbi,
                        next: ia,
                        slot: ib,
                        auto_focus: false,
                    })
            })?;
        let wo = app.open_window_element(WindowOptions::new("Osc").size(120.0, 120.0), |_| {
            HoverOscillator
        })?;
        wi.set(Some((wm, wf, wo)));
        Ok(())
    });
    let (wm, wf, wo) = wins.get().unwrap();

    // 1. Click 1 dismisses shield; Click 2 (without intervening redraw!) hits fractional right edge
    //    `0.1 + 0.3.next_down()` with matching `hit_test` and `Up` `local_position`, deduplicating cursor:
    let edge_x = 0.1_f32 + 0.3_f32.next_down();
    h.pointer(wm, PointerKind::Down(PointerButton::Primary), edge_x, 5.0);
    h.pointer(wm, PointerKind::Up(PointerButton::Primary), edge_x, 5.0);
    assert_eq!(hits.get(), 0);
    h.pointer(wm, PointerKind::Down(PointerButton::Primary), edge_x, 5.0);
    h.pointer(wm, PointerKind::Up(PointerButton::Primary), edge_x, 5.0);
    assert_eq!(hits.get(), 1);
    assert_eq!(
        h.platform
            .log
            .borrow()
            .iter()
            .filter(|e| e.starts_with("w0:cursor:"))
            .count(),
        1
    );

    // 2. Tab carrying `text: Some("\t")` switches focus to Field B without leaking "\t", then Escape clears focus:
    h.event(wf, PlatformWindowEvent::Focused(true));
    h.input(
        wf,
        InputEvent::Key {
            code: KeyCode::Tab,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::empty(),
            text: Some("\t".to_owned()),
        },
    );
    h.input(wf, InputEvent::Text("ok".to_owned()));
    assert_eq!(buf_b.borrow().as_str(), "ok");
    h.input(
        wf,
        InputEvent::Key {
            code: KeyCode::Escape,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::empty(),
            text: None,
        },
    );
    h.input(wf, InputEvent::Text("ignored".to_owned()));
    assert_eq!(buf_b.borrow().as_str(), "ok");

    // 3. Pathological `:hover` resize oscillator settles quiescently instead of spinning forever:
    h.pointer(wo, PointerKind::Move, 50.0, 50.0);
    assert_eq!(
        h.session.prepare_wait(&mut h.platform, h.now),
        WaitSchedule::Indefinite
    );
}
