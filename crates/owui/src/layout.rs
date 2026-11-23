//! Logical geometry primitives, layout constraints, and child measurement scopes.

// TODO(units): Encapsulate logical lengths/rects and distinguish element-local vs parent-local vs window-content coordinates.

pub(crate) mod spatial;

use std::marker::PhantomData;

use crate::element::nodes::MountedNodes;
use crate::identity::NodeSlotKey;

/// A two-dimensional coordinate or offset in logical units.
///
/// Coordinates must be finite when committed to placed geometry. Negative offsets are valid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    pub const ZERO: Self = Self::new(0.0, 0.0);

    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    pub const fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

/// Nonnegative finite width and height in logical units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Size {
    pub width: f32,
    pub height: f32,
}

impl Size {
    pub const ZERO: Self = Self::new(0.0, 0.0);

    pub const fn new(width: f32, height: f32) -> Self {
        Self { width, height }
    }

    /// Reports whether both axes are finite and nonnegative (`>= 0.0`).
    pub const fn is_valid(self) -> bool {
        self.width.is_finite() && self.height.is_finite() && self.width >= 0.0 && self.height >= 0.0
    }

    /// Reports whether both axes are finite and strictly positive (`> 0.0`).
    pub const fn is_positive(self) -> bool {
        self.width.is_finite() && self.height.is_finite() && self.width > 0.0 && self.height > 0.0
    }
}

/// An axis-aligned rectangle defined by its minimum origin and nonnegative extent.
///
/// Containment uses half-open intervals `[origin, origin + size)` on both axes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub origin: Point,
    pub size: Size,
}

impl Rect {
    pub const ZERO: Self = Self::new(Point::ZERO, Size::ZERO);

    pub const fn new(origin: Point, size: Size) -> Self {
        Self { origin, size }
    }

    /// Reports whether the origin, size, and upper endpoints are finite and nonnegative.
    pub fn is_valid(self) -> bool {
        self.origin.is_finite()
            && self.size.is_valid()
            && (self.origin.x + self.size.width).is_finite()
            && (self.origin.y + self.size.height).is_finite()
    }

    /// Tests half-open membership `[min, max)` when `size` has positive area.
    pub fn contains(self, point: Point) -> bool {
        point.x >= self.origin.x
            && point.y >= self.origin.y
            && point.x < self.origin.x + self.size.width
            && point.y < self.origin.y + self.size.height
    }

    /// Reports whether two half-open rectangles share a positive-area intersection.
    pub fn intersects(self, other: Self) -> bool {
        self.size.width > 0.0
            && self.size.height > 0.0
            && other.size.width > 0.0
            && other.size.height > 0.0
            && self.origin.x < other.origin.x + other.size.width
            && other.origin.x < self.origin.x + self.size.width
            && self.origin.y < other.origin.y + other.size.height
            && other.origin.y < self.origin.y + self.size.height
    }
}

/// Minimum and maximum size bounds supplied by a parent during layout.
///
/// Minimum bounds must be finite and nonnegative. Maximum bounds must be at least the
/// corresponding minimum and may be `+∞` (`f32::INFINITY`) to indicate an unbounded axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constraints {
    min: Size,
    max: Size,
}

impl Constraints {
    /// Creates validated constraints.
    ///
    /// # Panics
    ///
    /// Panics if `min` is negative or non-finite, if `max` is `NaN`, or if `max < min` on either axis.
    pub fn new(min: Size, max: Size) -> Self {
        assert!(
            min.is_valid(),
            "constraint minimum must be finite and nonnegative: {min:?}"
        );
        assert!(
            !max.width.is_nan()
                && !max.height.is_nan()
                && max.width >= min.width
                && max.height >= min.height,
            "constraint maximum {max:?} must be >= minimum {min:?} and non-NaN"
        );
        Self { min, max }
    }

    /// Creates tight constraints forcing an exact finite size.
    ///
    /// # Panics
    ///
    /// Panics if `size` is negative or non-finite.
    pub fn tight(size: Size) -> Self {
        assert!(
            size.is_valid(),
            "tight constraint size must be finite and nonnegative: {size:?}"
        );
        Self {
            min: size,
            max: size,
        }
    }

    /// Creates loose constraints from `Size::ZERO` up to `max`.
    pub fn loose(max: Size) -> Self {
        Self::new(Size::ZERO, max)
    }

    pub const fn min(self) -> Size {
        self.min
    }

    pub const fn max(self) -> Size {
        self.max
    }

    pub fn is_tight(self) -> bool {
        self.min == self.max
    }

    /// Clamps a finite nonnegative `size` into `[min, max]`.
    ///
    /// # Panics
    ///
    /// Panics if `size` is negative or non-finite.
    pub fn constrain(self, size: Size) -> Size {
        assert!(
            size.is_valid(),
            "measured size must be finite and nonnegative: {size:?}"
        );
        Size::new(
            size.width.clamp(self.min.width, self.max.width),
            size.height.clamp(self.min.height, self.max.height),
        )
    }
}

/// Scoped capability for measuring and placing direct children of one element.
///
/// Direct child membership is sealed by reconciliation before `layout` runs.
/// `LayoutPass` is thread-affine (`!Send` and `!Sync`) and cannot outlive the layout callback.
pub struct LayoutPass<'a> {
    pub(crate) parent_slot: NodeSlotKey,
    pub(crate) layout: &'a mut spatial::WindowLayout,
    pub(crate) nodes: &'a mut MountedNodes,
    pub(crate) env: spatial::LayoutEnv,
    pub(crate) _not_send_sync: PhantomData<*mut ()>,
}
