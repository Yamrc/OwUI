//! Device-independent measurement units used by OwUI's public value types.
//!
//! `Px` is the logical pixel unit used by UI authors. `DevicePx` is the continuous physical
//! pixel unit used at the platform and presentation boundary. Other units retain their meaning
//! until a subsystem with the required context resolves them.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A logical pixel used by layout, interaction, and drawing APIs.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Px(f32);

impl Px {
    /// The zero logical length.
    pub const ZERO: Self = Self(0.0);

    /// Creates a logical pixel value.
    pub const fn new(value: f32) -> Self {
        Self(value)
    }

    /// Returns the stored logical pixel value.
    pub const fn value(self) -> f32 {
        self.0
    }

    /// Reports whether the value is finite.
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Returns the absolute value.
    pub fn abs(self) -> Self {
        Self(self.0.abs())
    }

    /// Returns the smaller of two values.
    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    /// Returns the larger of two values.
    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    /// Clamps the value to the inclusive range `[min, max]`.
    pub fn clamp(self, min: Self, max: Self) -> Self {
        Self(self.0.clamp(min.0, max.0))
    }

    /// Rounds to the nearest integral logical pixel.
    pub fn round(self) -> Self {
        Self(self.0.round())
    }

    /// Rounds toward negative infinity.
    pub fn floor(self) -> Self {
        Self(self.0.floor())
    }

    /// Rounds toward positive infinity.
    pub fn ceil(self) -> Self {
        Self(self.0.ceil())
    }
}

/// A continuous physical device-pixel value.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct DevicePx(f64);

impl DevicePx {
    /// The zero device-pixel value.
    pub const ZERO: Self = Self(0.0);

    /// Creates a continuous device-pixel value.
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// Returns the stored device-pixel value.
    pub const fn value(self) -> f64 {
        self.0
    }

    /// Reports whether the value is finite.
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Returns the absolute value.
    pub fn abs(self) -> Self {
        Self(self.0.abs())
    }

    /// Returns the smaller of two values.
    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    /// Returns the larger of two values.
    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    /// Clamps the value to the inclusive range `[min, max]`.
    pub fn clamp(self, min: Self, max: Self) -> Self {
        Self(self.0.clamp(min.0, max.0))
    }

    /// Rounds to the nearest integral device pixel.
    pub fn round(self) -> Self {
        Self(self.0.round())
    }

    /// Rounds toward negative infinity.
    pub fn floor(self) -> Self {
        Self(self.0.floor())
    }

    /// Rounds toward positive infinity.
    pub fn ceil(self) -> Self {
        Self(self.0.ceil())
    }
}

/// A length relative to the root font size.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Rem(f32);

impl Rem {
    /// Creates a root-font-relative length.
    pub const fn new(value: f32) -> Self {
        Self(value)
    }

    /// Returns the stored multiplier.
    pub const fn value(self) -> f32 {
        self.0
    }

    /// Reports whether the value is finite.
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

/// A length relative to the current font size.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Em(f32);

impl Em {
    /// Creates a current-font-relative length.
    pub const fn new(value: f32) -> Self {
        Self(value)
    }

    /// Returns the stored multiplier.
    pub const fn value(self) -> f32 {
        self.0
    }

    /// Reports whether the value is finite.
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

/// A ratio expressed as a percentage.
///
/// The stored value is a ratio: `Percent::from_percent(50.0).ratio()` is `0.5`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Percent(f32);

impl Percent {
    /// Zero percent.
    pub const ZERO: Self = Self(0.0);

    /// One hundred percent.
    pub const FULL: Self = Self(1.0);

    /// Creates a percentage from a unitless ratio.
    pub const fn from_ratio(ratio: f32) -> Self {
        Self(ratio)
    }

    /// Creates a percentage from its human-facing numeric value.
    pub const fn from_percent(percent: f32) -> Self {
        Self(percent / 100.0)
    }

    /// Returns the stored unitless ratio.
    pub const fn ratio(self) -> f32 {
        self.0
    }

    /// Returns the human-facing percentage value.
    pub const fn percent(self) -> f32 {
        self.0 * 100.0
    }

    /// Reports whether the value is finite.
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

/// An angle stored in radians.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Angle(f32);

impl Angle {
    /// The zero angle.
    pub const ZERO: Self = Self(0.0);

    /// Creates an angle from radians without normalizing it.
    pub const fn from_radians(radians: f32) -> Self {
        Self(radians)
    }

    /// Creates an angle from degrees without normalizing it.
    pub fn from_degrees(degrees: f32) -> Self {
        Self(degrees.to_radians())
    }

    /// Returns the angle in radians.
    pub const fn radians(self) -> f32 {
        self.0
    }

    /// Returns the angle in degrees.
    pub fn degrees(self) -> f32 {
        self.0.to_degrees()
    }

    /// Reports whether the value is finite.
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }
}

/// A strictly positive finite logical-to-device scale factor.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct ScaleFactor(f64);

impl ScaleFactor {
    /// The neutral one-to-one scale factor.
    pub const ONE: Self = Self(1.0);

    /// Creates a scale factor when `value` is finite and strictly positive.
    pub fn try_new(value: f64) -> Option<Self> {
        (value.is_finite() && value > 0.0).then_some(Self(value))
    }

    /// Returns the scale factor value.
    pub const fn value(self) -> f64 {
        self.0
    }

    /// Converts a logical pixel to a continuous device pixel.
    pub fn to_device(self, value: Px) -> DevicePx {
        DevicePx::new(f64::from(value.0) * self.0)
    }

    /// Converts a continuous device pixel to a logical pixel.
    pub fn to_logical(self, value: DevicePx) -> Px {
        Px::new((value.0 / self.0) as f32)
    }
}

impl Default for ScaleFactor {
    fn default() -> Self {
        Self::ONE
    }
}

macro_rules! impl_scalar_unit {
    ($unit:ty, $scalar:ty) => {
        impl Add for $unit {
            type Output = Self;

            fn add(self, rhs: Self) -> Self::Output {
                Self(self.0 + rhs.0)
            }
        }

        impl AddAssign for $unit {
            fn add_assign(&mut self, rhs: Self) {
                self.0 += rhs.0;
            }
        }

        impl Sub for $unit {
            type Output = Self;

            fn sub(self, rhs: Self) -> Self::Output {
                Self(self.0 - rhs.0)
            }
        }

        impl SubAssign for $unit {
            fn sub_assign(&mut self, rhs: Self) {
                self.0 -= rhs.0;
            }
        }

        impl Mul<$scalar> for $unit {
            type Output = Self;

            fn mul(self, rhs: $scalar) -> Self::Output {
                Self(self.0 * rhs)
            }
        }

        impl MulAssign<$scalar> for $unit {
            fn mul_assign(&mut self, rhs: $scalar) {
                self.0 *= rhs;
            }
        }

        impl Div<$scalar> for $unit {
            type Output = Self;

            fn div(self, rhs: $scalar) -> Self::Output {
                Self(self.0 / rhs)
            }
        }

        impl DivAssign<$scalar> for $unit {
            fn div_assign(&mut self, rhs: $scalar) {
                self.0 /= rhs;
            }
        }

        impl Div<Self> for $unit {
            type Output = $scalar;

            fn div(self, rhs: Self) -> Self::Output {
                self.0 / rhs.0
            }
        }

        impl Neg for $unit {
            type Output = Self;

            fn neg(self) -> Self::Output {
                Self(-self.0)
            }
        }
    };
}

impl_scalar_unit!(Px, f32);
impl_scalar_unit!(DevicePx, f64);
impl_scalar_unit!(Rem, f32);
impl_scalar_unit!(Em, f32);
impl_scalar_unit!(Percent, f32);
impl_scalar_unit!(Angle, f32);

impl Mul<Percent> for Px {
    type Output = Self;

    fn mul(self, rhs: Percent) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

impl Mul<Px> for Percent {
    type Output = Px;

    fn mul(self, rhs: Px) -> Self::Output {
        rhs * self
    }
}

impl Mul<Percent> for DevicePx {
    type Output = Self;

    fn mul(self, rhs: Percent) -> Self::Output {
        Self(self.0 * f64::from(rhs.0))
    }
}

impl Mul<DevicePx> for Percent {
    type Output = DevicePx;

    fn mul(self, rhs: DevicePx) -> Self::Output {
        rhs * self
    }
}

impl Mul<ScaleFactor> for Px {
    type Output = DevicePx;

    fn mul(self, rhs: ScaleFactor) -> Self::Output {
        rhs.to_device(self)
    }
}

impl Mul<Px> for ScaleFactor {
    type Output = DevicePx;

    fn mul(self, rhs: Px) -> Self::Output {
        self.to_device(rhs)
    }
}

impl Div<ScaleFactor> for DevicePx {
    type Output = Px;

    fn div(self, rhs: ScaleFactor) -> Self::Output {
        rhs.to_logical(self)
    }
}

/// Extension methods for constructing OwUI units from numeric literals.
pub trait Units {
    /// Constructs a logical pixel value.
    fn px(self) -> Px;

    /// Constructs a root-font-relative length.
    fn rem(self) -> Rem;

    /// Constructs a current-font-relative length.
    fn em(self) -> Em;

    /// Constructs a percentage from its human-facing numeric value.
    fn pct(self) -> Percent;

    /// Constructs an angle from degrees.
    fn deg(self) -> Angle;

    /// Constructs an angle from radians.
    fn rad(self) -> Angle;
}

macro_rules! impl_units_for {
    ($($number:ty),+ $(,)?) => {
        $(
            impl Units for $number {
                fn px(self) -> Px {
                    Px::new(self as f32)
                }

                fn rem(self) -> Rem {
                    Rem::new(self as f32)
                }

                fn em(self) -> Em {
                    Em::new(self as f32)
                }

                fn pct(self) -> Percent {
                    Percent::from_percent(self as f32)
                }

                fn deg(self) -> Angle {
                    Angle::from_degrees(self as f32)
                }

                fn rad(self) -> Angle {
                    Angle::from_radians(self as f32)
                }
            }
        )+
    };
}

impl_units_for!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);
