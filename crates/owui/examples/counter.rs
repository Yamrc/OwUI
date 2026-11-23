#![forbid(unsafe_code)]
//! Minimal single-window counter demonstrating custom `Element` authoring and stateful `View`
//! composition over the desktop event loop.

use std::error::Error;

use owui::application::Application;
use owui::color::Color;
use owui::element::{ChildReconciler, Element, IntoElement, MountScope, UpdateScope};
use owui::input::{
    CursorIcon, EventDispatch, EventPhase, InputEvent, PointerButton, PointerKind, Propagation,
};
use owui::layout::{Constraints, LayoutPass, Point, Rect, Size};
use owui::scene::Canvas;
use owui::view::{Action, BuildScope, Rebuild, View};
use owui::window::WindowOptions;

const SURFACE_BG: Color = Color::rgb8(0x18, 0x1E, 0x2C);
const BUTTON_IDLE: Color = Color::rgb8(0x2B, 0x3A, 0x55);
const BUTTON_HOVER: Color = Color::rgb8(0x37, 0x4B, 0x6D);
const BUTTON_ACTIVE: Color = Color::rgb8(0x21, 0x6E, 0xB8);
const BUTTON_BORDER: Color = Color::rgb8(0x6D, 0x9E, 0xD8);

#[derive(Default)]
struct ButtonState {
    hovered: bool,
    pressed: bool,
    size: Size,
}

struct CounterButton {
    label: String,
    on_click: Action<()>,
}

impl Element for CounterButton {
    type State = ButtonState;

    fn mount(&mut self, _scope: &mut MountScope) -> Self::State {
        ButtonState::default()
    }

    fn update(&mut self, _state: &mut Self::State, previous: &Self, scope: &mut UpdateScope) {
        if self.label != previous.label {
            scope.mark_paint_dirty();
        }
    }

    fn layout(
        &mut self,
        state: &mut Self::State,
        _pass: &mut LayoutPass,
        constraints: Constraints,
    ) -> Size {
        let size = constraints.constrain(Size::new(240.0, 64.0));
        state.size = size;
        size
    }

    fn hit_test(&self, _state: &Self::State, size: Size, local_point: Point) -> bool {
        Rect::new(Point::ZERO, size).contains(local_point)
    }

    fn event(
        &self,
        state: &mut Self::State,
        event: &InputEvent,
        dispatch: &mut EventDispatch,
    ) -> Propagation {
        if dispatch.phase() != EventPhase::Target {
            return Propagation::Continue;
        }

        let InputEvent::Pointer { id, kind, .. } = event else {
            return Propagation::Continue;
        };

        match kind {
            PointerKind::Enter => {
                state.hovered = true;
                dispatch.window().set_cursor(CursorIcon::Pointer);
                dispatch.mark_paint_dirty();
            }
            PointerKind::Leave => {
                state.hovered = false;
                dispatch.window().set_cursor(CursorIcon::Default);
                dispatch.mark_paint_dirty();
            }
            PointerKind::Down(PointerButton::Primary) => {
                state.pressed = true;
                dispatch.capture_pointer(*id);
                dispatch.mark_paint_dirty();
                return Propagation::Stop;
            }
            PointerKind::Up(PointerButton::Primary) => {
                let was_pressed = state.pressed;
                state.pressed = false;
                dispatch.mark_paint_dirty();
                if was_pressed
                    && dispatch
                        .local_position()
                        .is_some_and(|pt| Rect::new(Point::ZERO, state.size).contains(pt))
                {
                    dispatch.trigger(&self.on_click, ());
                }
                return Propagation::Stop;
            }
            PointerKind::Cancel => {
                state.pressed = false;
                state.hovered = false;
                dispatch.mark_paint_dirty();
            }
            _ => {}
        }

        Propagation::Continue
    }

    fn paint(&self, state: &Self::State, canvas: &mut Canvas, size: Size) {
        let fill = if state.pressed {
            BUTTON_ACTIVE
        } else if state.hovered {
            BUTTON_HOVER
        } else {
            BUTTON_IDLE
        };
        let bounds = Rect::new(Point::ZERO, size);
        canvas.fill_rect(bounds, fill);
        canvas.stroke_rect(bounds, BUTTON_BORDER, 2.0);
        canvas.draw_text(Point::new(22.0, 24.0), self.label.as_str(), Color::WHITE);
    }
}

struct CenteredStage<C: IntoElement + 'static> {
    background: Color,
    header: String,
    child: Option<C>,
}

impl<C: IntoElement + 'static> Element for CenteredStage<C> {
    type State = ();

    fn mount(&mut self, _scope: &mut MountScope) -> Self::State {}

    fn reconcile(&mut self, _state: &mut Self::State, children: &mut ChildReconciler) {
        if let Some(child) = self.child.take() {
            children.push(child);
        }
    }

    fn layout(
        &mut self,
        _state: &mut Self::State,
        pass: &mut LayoutPass,
        constraints: Constraints,
    ) -> Size {
        let own_size = constraints.max();
        if pass.child_count() == 1 {
            let child = pass.child(0);
            let child_size = pass.measure(child, Constraints::loose(own_size));
            let origin = Point::new(
                ((own_size.width - child_size.width) * 0.5).max(0.0),
                ((own_size.height - child_size.height) * 0.5).max(0.0),
            );
            pass.place(child, origin);
        }
        own_size
    }

    fn paint(&self, _state: &Self::State, canvas: &mut Canvas, size: Size) {
        canvas.fill_rect(Rect::new(Point::ZERO, size), self.background);
        canvas.draw_text(
            Point::new(20.0, 20.0),
            self.header.as_str(),
            Color::rgb8(0xB8, 0xC7, 0xE0),
        );
    }
}

struct CounterView {
    clicks: usize,
}

impl View for CounterView {
    fn build(&self, scope: &BuildScope<Self>) -> impl IntoElement {
        let on_click = scope.action(|this, view_scope, ()| {
            this.clicks += 1;
            let _ = view_scope
                .window()
                .set_title(format!("OwUI Counter - {} clicks", this.clicks));
            Rebuild::This
        });

        CenteredStage {
            background: SURFACE_BG,
            header: format!("Clicks recorded: {}", self.clicks),
            child: Some(CounterButton {
                label: format!("Increment ({})", self.clicks),
                on_click,
            }),
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    Application::new().run(|app| {
        app.open_window(
            WindowOptions::new("OwUI Counter")
                .size(480.0, 320.0)
                .min_size(280.0, 200.0),
            |_| CounterView { clicks: 0 },
        )?;
        Ok(())
    })?;
    Ok(())
}
