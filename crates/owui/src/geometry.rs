//! Device-independent two-dimensional geometry primitives.
//!
//! Geometry values are generic over their scalar unit, with [`crate::units::Px`] as the default
//! logical UI unit. This module describes values and transformations; layout, hit testing, and
//! rendering decide how those values participate in their respective pipelines.

use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use crate::units::{Angle, DevicePx, Px, ScaleFactor};

/// A position in a two-dimensional space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point<U = Px> {
    pub x: U,
    pub y: U,
}

impl<U> Point<U> {
    /// Creates a point from two coordinates.
    pub const fn new(x: U, y: U) -> Self {
        Self { x, y }
    }
}

impl Point<Px> {
    /// The logical origin.
    pub const ZERO: Self = Self::new(Px::ZERO, Px::ZERO);

    /// Converts this logical point to continuous device coordinates.
    pub fn to_device(self, scale: ScaleFactor) -> Point<DevicePx> {
        Point::new(scale.to_device(self.x), scale.to_device(self.y))
    }
}

impl Point<DevicePx> {
    /// Converts this continuous device point to logical coordinates.
    pub fn to_logical(self, scale: ScaleFactor) -> Point<Px> {
        Point::new(scale.to_logical(self.x), scale.to_logical(self.y))
    }
}

/// A displacement or direction in a two-dimensional space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vector<U = Px> {
    pub x: U,
    pub y: U,
}

impl<U> Vector<U> {
    /// Creates a vector from two components.
    pub const fn new(x: U, y: U) -> Self {
        Self { x, y }
    }
}

impl Vector<Px> {
    /// The zero displacement.
    pub const ZERO: Self = Self::new(Px::ZERO, Px::ZERO);

    /// Converts this logical vector to continuous device coordinates.
    pub fn to_device(self, scale: ScaleFactor) -> Vector<DevicePx> {
        Vector::new(scale.to_device(self.x), scale.to_device(self.y))
    }
}

impl Vector<DevicePx> {
    /// Converts this continuous device vector to logical coordinates.
    pub fn to_logical(self, scale: ScaleFactor) -> Vector<Px> {
        Vector::new(scale.to_logical(self.x), scale.to_logical(self.y))
    }
}

/// A non-oriented extent in a two-dimensional space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Size<U = Px> {
    pub width: U,
    pub height: U,
}

impl<U> Size<U> {
    /// Creates a size from width and height.
    pub const fn new(width: U, height: U) -> Self {
        Self { width, height }
    }
}

impl Size<Px> {
    /// The zero logical size.
    pub const ZERO: Self = Self::new(Px::ZERO, Px::ZERO);

    /// Converts this logical size to continuous device coordinates.
    pub fn to_device(self, scale: ScaleFactor) -> Size<DevicePx> {
        Size::new(scale.to_device(self.width), scale.to_device(self.height))
    }
}

impl Size<DevicePx> {
    /// Converts this continuous device size to logical coordinates.
    pub fn to_logical(self, scale: ScaleFactor) -> Size<Px> {
        Size::new(scale.to_logical(self.width), scale.to_logical(self.height))
    }
}

/// An axis-aligned rectangle with half-open bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect<U = Px> {
    pub origin: Point<U>,
    pub size: Size<U>,
}

impl<U> Rect<U> {
    /// Creates a rectangle from its origin and extent.
    pub const fn new(origin: Point<U>, size: Size<U>) -> Self {
        Self { origin, size }
    }
}

impl<U> Rect<U>
where
    U: Copy + Add<Output = U>,
{
    /// Returns the exclusive lower-right point of the rectangle.
    pub fn max_point(self) -> Point<U> {
        Point::new(
            self.origin.x + self.size.width,
            self.origin.y + self.size.height,
        )
    }

    /// Tests membership using half-open intervals on both axes.
    pub fn contains(self, point: Point<U>) -> bool
    where
        U: PartialOrd,
    {
        let max = self.max_point();
        point.x >= self.origin.x && point.y >= self.origin.y && point.x < max.x && point.y < max.y
    }

    /// Translates the rectangle by a vector.
    pub fn translate(self, offset: Vector<U>) -> Self {
        Self::new(
            Point::new(self.origin.x + offset.x, self.origin.y + offset.y),
            self.size,
        )
    }
}

impl<U> Rect<U>
where
    U: Copy + Default + PartialOrd + Add<Output = U> + Sub<Output = U>,
{
    /// Reports whether two rectangles overlap with positive area.
    pub fn intersects(self, other: Self) -> bool {
        self.intersection(other).is_some()
    }

    /// Returns the positive-area intersection, if one exists.
    pub fn intersection(self, other: Self) -> Option<Self> {
        let self_max = self.max_point();
        let other_max = other.max_point();
        let min_x = if self.origin.x > other.origin.x {
            self.origin.x
        } else {
            other.origin.x
        };
        let min_y = if self.origin.y > other.origin.y {
            self.origin.y
        } else {
            other.origin.y
        };
        let max_x = if self_max.x < other_max.x {
            self_max.x
        } else {
            other_max.x
        };
        let max_y = if self_max.y < other_max.y {
            self_max.y
        } else {
            other_max.y
        };

        if max_x <= min_x || max_y <= min_y {
            return None;
        }

        Some(Self::new(
            Point::new(min_x, min_y),
            Size::new(max_x - min_x, max_y - min_y),
        ))
    }

    /// Expands the rectangle by the supplied edge values.
    pub fn outset(self, edges: Edges<U>) -> Self {
        Self::new(
            Point::new(self.origin.x - edges.left, self.origin.y - edges.top),
            Size::new(
                self.size.width + edges.left + edges.right,
                self.size.height + edges.top + edges.bottom,
            ),
        )
    }

    /// Shrinks the rectangle by the supplied edge values.
    pub fn inset(self, edges: Edges<U>) -> Self {
        Self::new(
            Point::new(self.origin.x + edges.left, self.origin.y + edges.top),
            Size::new(
                self.size.width - edges.left - edges.right,
                self.size.height - edges.top - edges.bottom,
            ),
        )
    }
}

impl Rect<Px> {
    /// The empty logical rectangle at the origin.
    pub const ZERO: Self = Self::new(Point::ZERO, Size::ZERO);

    /// Converts this logical rectangle to continuous device coordinates.
    pub fn to_device(self, scale: ScaleFactor) -> Rect<DevicePx> {
        Rect::new(self.origin.to_device(scale), self.size.to_device(scale))
    }
}

impl Rect<DevicePx> {
    /// Converts this continuous device rectangle to logical coordinates.
    pub fn to_logical(self, scale: ScaleFactor) -> Rect<Px> {
        Rect::new(self.origin.to_logical(scale), self.size.to_logical(scale))
    }
}

impl<U> Add<Vector<U>> for Point<U>
where
    U: Add<Output = U>,
{
    type Output = Self;

    fn add(self, rhs: Vector<U>) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl<U> AddAssign<Vector<U>> for Point<U>
where
    U: AddAssign,
{
    fn add_assign(&mut self, rhs: Vector<U>) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl<U> Sub<Vector<U>> for Point<U>
where
    U: Sub<Output = U>,
{
    type Output = Self;

    fn sub(self, rhs: Vector<U>) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl<U> Sub for Point<U>
where
    U: Sub<Output = U>,
{
    type Output = Vector<U>;

    fn sub(self, rhs: Self) -> Self::Output {
        Vector::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl<U> Add for Vector<U>
where
    U: Add<Output = U>,
{
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl<U> AddAssign for Vector<U>
where
    U: AddAssign,
{
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl<U> Sub for Vector<U>
where
    U: Sub<Output = U>,
{
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl<U> SubAssign for Vector<U>
where
    U: SubAssign,
{
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl<U> Neg for Vector<U>
where
    U: Neg<Output = U>,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.x, -self.y)
    }
}

impl<U, Scalar> Mul<Scalar> for Vector<U>
where
    U: Mul<Scalar, Output = U>,
    Scalar: Copy,
{
    type Output = Self;

    fn mul(self, rhs: Scalar) -> Self::Output {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl<U, Scalar> Mul<Scalar> for Size<U>
where
    U: Mul<Scalar, Output = U>,
    Scalar: Copy,
{
    type Output = Self;

    fn mul(self, rhs: Scalar) -> Self::Output {
        Self::new(self.width * rhs, self.height * rhs)
    }
}

/// Four edge values ordered as top, right, bottom, and left.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Edges<T> {
    pub top: T,
    pub right: T,
    pub bottom: T,
    pub left: T,
}

impl<T: Copy> Edges<T> {
    /// Creates four equal edge values.
    pub const fn all(value: T) -> Self {
        Self {
            top: value,
            right: value,
            bottom: value,
            left: value,
        }
    }

    /// Creates symmetric horizontal and vertical edge values.
    pub const fn symmetric(horizontal: T, vertical: T) -> Self {
        Self {
            top: vertical,
            right: horizontal,
            bottom: vertical,
            left: horizontal,
        }
    }
}

/// Four corner values ordered clockwise from the top-left corner.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Corners<T> {
    pub top_left: T,
    pub top_right: T,
    pub bottom_right: T,
    pub bottom_left: T,
}

impl<T: Copy> Corners<T> {
    /// Creates four equal corner values.
    pub const fn all(value: T) -> Self {
        Self {
            top_left: value,
            top_right: value,
            bottom_right: value,
            bottom_left: value,
        }
    }
}

/// A horizontal or vertical axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    Horizontal,
    Vertical,
}

/// A two-dimensional affine transform operating on logical [`Px`] coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    m11: f32,
    m12: f32,
    m21: f32,
    m22: f32,
    translation: Vector<Px>,
}

impl Transform {
    /// The identity transform.
    pub const IDENTITY: Self = Self {
        m11: 1.0,
        m12: 0.0,
        m21: 0.0,
        m22: 1.0,
        translation: Vector::ZERO,
    };

    /// Creates a translation transform.
    pub const fn translation(offset: Vector<Px>) -> Self {
        Self {
            translation: offset,
            ..Self::IDENTITY
        }
    }

    /// Creates a scale transform around the origin.
    pub const fn scale(x: f32, y: f32) -> Self {
        Self {
            m11: x,
            m12: 0.0,
            m21: 0.0,
            m22: y,
            translation: Vector::ZERO,
        }
    }

    /// Creates a rotation transform around the origin.
    pub fn rotation(angle: Angle) -> Self {
        let (sin, cos) = angle.radians().sin_cos();
        Self {
            m11: cos,
            m12: sin,
            m21: -sin,
            m22: cos,
            translation: Vector::ZERO,
        }
    }

    /// Applies `self` and then `next` to a point.
    pub fn then(self, next: Self) -> Self {
        Self {
            m11: next.m11 * self.m11 + next.m21 * self.m12,
            m12: next.m12 * self.m11 + next.m22 * self.m12,
            m21: next.m11 * self.m21 + next.m21 * self.m22,
            m22: next.m12 * self.m21 + next.m22 * self.m22,
            translation: Vector::new(
                self.translation.x * next.m11 + self.translation.y * next.m21 + next.translation.x,
                self.translation.x * next.m12 + self.translation.y * next.m22 + next.translation.y,
            ),
        }
    }

    /// Transforms a logical point, including translation.
    pub fn transform_point(self, point: Point<Px>) -> Point<Px> {
        Point::new(
            Px::new(
                point.x.value() * self.m11
                    + point.y.value() * self.m21
                    + self.translation.x.value(),
            ),
            Px::new(
                point.x.value() * self.m12
                    + point.y.value() * self.m22
                    + self.translation.y.value(),
            ),
        )
    }

    /// Transforms a logical vector without applying translation.
    pub fn transform_vector(self, vector: Vector<Px>) -> Vector<Px> {
        Vector::new(
            Px::new(vector.x.value() * self.m11 + vector.y.value() * self.m21),
            Px::new(vector.x.value() * self.m12 + vector.y.value() * self.m22),
        )
    }

    /// Returns the inverse transform, or `None` for a singular or non-finite matrix.
    pub fn inverse(self) -> Option<Self> {
        let determinant = self.m11 * self.m22 - self.m21 * self.m12;
        if !determinant.is_finite() || determinant.abs() <= f32::EPSILON {
            return None;
        }

        let m11 = self.m22 / determinant;
        let m12 = -self.m12 / determinant;
        let m21 = -self.m21 / determinant;
        let m22 = self.m11 / determinant;
        let translation = Vector::new(
            Px::new(-(self.translation.x.value() * m11 + self.translation.y.value() * m21)),
            Px::new(-(self.translation.x.value() * m12 + self.translation.y.value() * m22)),
        );
        Some(Self {
            m11,
            m12,
            m21,
            m22,
            translation,
        })
    }

    /// Transforms the four corners and returns their axis-aligned bounding rectangle.
    pub fn transform_rect(self, rect: Rect<Px>) -> Rect<Px> {
        let max = rect.max_point();
        let corners = [
            rect.origin,
            Point::new(max.x, rect.origin.y),
            Point::new(rect.origin.x, max.y),
            max,
        ];
        let first = self.transform_point(corners[0]);
        let mut min_x = first.x.value();
        let mut min_y = first.y.value();
        let mut max_x = min_x;
        let mut max_y = min_y;

        for corner in corners.iter().skip(1).copied() {
            let point = self.transform_point(corner);
            min_x = min_x.min(point.x.value());
            min_y = min_y.min(point.y.value());
            max_x = max_x.max(point.x.value());
            max_y = max_y.max(point.y.value());
        }

        Rect::new(
            Point::new(Px::new(min_x), Px::new(min_y)),
            Size::new(Px::new(max_x - min_x), Px::new(max_y - min_y)),
        )
    }
}
