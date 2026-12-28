//! `Vector2` — 1:1 Rust port of Three.js r188 `src/math/Vector2.js`.
//!
//! # Numerical parity
//!
//! Every method mirrors the JavaScript source operation-for-operation,
//! including `Math.min` / `Math.max` `NaN` propagation, `Math.round` ties
//! toward `+Infinity`, and the `length() || 1` zero-guard in `normalize`.
//!
//! # Aliases
//!
//! JavaScript exposes `width` / `height` as property aliases of `x` / `y`.
//! Rust has no properties, so this port provides `width()` / `height()` getters
//! and `set_width()` / `set_height()` setters alongside the public fields.
//!
//! # Extensions
//!
//! `new_scalar`, `from_vec2`, `from_point2`, `x()` / `y()` getters,
//! `is_zero` / `is_nan` / `is_finite`, `to_array_writable`,
//! `from_array_offset`, `from_slice`, operator overloads and `From`
//! conversions are Rust-only conveniences.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector2` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Most accessors could be `const`, but parity is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit, not `hypot`.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::op_ref)] // Reference operator overloads are intentional.

// Clippy allows for the 1:1 Three.js port. These idioms are intentional and
// must not be "fixed":
// * `self -> Self` methods mirror JS `return this` (no `#[must_use]`).
// * Inherent `add`/`sub`/`mul`/`div` mirror the JS method names.
// * `(a + c) / 2` mirrors JS exactly; `midpoint` would change the bits.
// * Exact JS float literals, `== 0.0` comparisons and `!=` are required for
//   numerical parity.
#![allow(clippy::return_self_not_must_use)]
#![allow(clippy::should_implement_trait)]
#![allow(clippy::manual_midpoint)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::mixed_attributes_style)]
#![allow(clippy::if_same_then_else)]
#![allow(clippy::if_not_else)]
#![allow(clippy::type_complexity)]
#![allow(clippy::decimal_bitwise_operands)]
#![allow(clippy::used_underscore_binding)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]
#![allow(clippy::bool_assert_comparison)]

use std::f32::consts::{FRAC_PI_2, PI};
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign,
};

use bytemuck::{Pod, Zeroable};
use glam::Vec2;

use crate::math_utils::{
    clamp, js_max, js_min, or_one, rand_float, BufferAttributeView,
};
use crate::matrix3::Matrix3;

/// A 2D vector.
///
/// A `Vector2` is an ordered pair of numbers `(x, y)` which can be used to
/// represent a point in 2D space, a direction and length, or any arbitrary
/// ordered pair of numbers.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
pub struct Vector2 {
    /// The x value of this vector.
    pub x: f32,
    /// The y value of this vector.
    pub y: f32,
}

// SAFETY: `Vector2` is `#[repr(C)]`, contains only two `f32`s, is `Copy` and
// has no padding. Any bit pattern is a valid value.
#[allow(unsafe_code)]
unsafe impl Pod for Vector2 {}

// SAFETY: `Vector2` is `#[repr(C)]` and all-zero bytes are a valid value.
#[allow(unsafe_code)]
unsafe impl Zeroable for Vector2 {}

impl Vector2 {
    /// A vector with all components zero.
    pub const ZERO: Vector2 = Vector2::new(0.0, 0.0);
    /// A vector with all components one.
    pub const ONE: Vector2 = Vector2::new(1.0, 1.0);
    /// The unit vector along the x axis.
    pub const UNIT_X: Vector2 = Vector2::new(1.0, 0.0);
    /// The unit vector along the y axis.
    pub const UNIT_Y: Vector2 = Vector2::new(0.0, 1.0);
    /// The negated unit vector along the x axis.
    pub const NEG_UNIT_X: Vector2 = Vector2::new(-1.0, 0.0);
    /// The negated unit vector along the y axis.
    pub const NEG_UNIT_Y: Vector2 = Vector2::new(0.0, -1.0);
    /// A vector with all components minus one.
    pub const NEG_ONE: Vector2 = Vector2::new(-1.0, -1.0);
    /// A vector with all components negative zero.
    pub const NEG_ZERO: Vector2 = Vector2::new(-0.0, -0.0);
    /// A vector with all components `NaN`.
    pub const NAN: Vector2 = Vector2::new(f32::NAN, f32::NAN);
    /// A vector with all components positive infinity.
    pub const INFINITY: Vector2 = Vector2::new(f32::INFINITY, f32::INFINITY);
    /// A vector with all components negative infinity.
    pub const NEG_INFINITY: Vector2 = Vector2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);

    /// Constructs a new 2D vector.
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Constructs a new 2D vector with both components equal to `scalar`.
    ///
    /// Extension: Three.js has no `Vector2.newScalar` constructor.
    pub const fn new_scalar(scalar: f32) -> Self {
        Self { x: scalar, y: scalar }
    }

    /// Constructs a vector from the first two values of `array`.
    ///
    /// # Panics
    /// Panics if `array` has fewer than two elements.
    pub fn from_array(array: &[f32]) -> Self {
        Self::from_array_offset(array, 0)
    }

    /// Constructs a vector from the first two values of `array`.
    ///
    /// Alias of [`Vector2::from_array`].
    ///
    /// # Panics
    /// Panics if `array` has fewer than two elements.
    pub fn from_slice(array: &[f32]) -> Self {
        Self::from_array(array)
    }

    /// Constructs a vector from `array[offset..offset + 2]`.
    ///
    /// # Panics
    /// Panics if `array` is too short.
    pub fn from_array_offset(array: &[f32], offset: usize) -> Self {
        Self {
            x: array[offset],
            y: array[offset + 1],
        }
    }

    /// Constructs a `Vector2` from a `glam::Vec2`.
    pub fn from_vec2(v: Vec2) -> Self {
        Self::new(v.x, v.y)
    }

    /// Constructs a `Vector2` from any value convertible into a `Vector2`.
    ///
    /// Extension: the contract mentions `from_point2`, but glam 0.34 has no
    /// `Point2` type; this accepts anything `Into<Vector2>` (e.g. `[f32; 2]`).
    pub fn from_point2<P: Into<Vector2>>(p: P) -> Self {
        p.into()
    }

    /// Returns the x component.
    pub fn x(&self) -> f32 {
        self.x
    }

    /// Returns the y component.
    pub fn y(&self) -> f32 {
        self.y
    }

    /// Returns the `width` alias of the x component.
    pub fn width(&self) -> f32 {
        self.x
    }

    /// Returns the `height` alias of the y component.
    pub fn height(&self) -> f32 {
        self.y
    }

    /// Sets the `width` alias (x component).
    pub fn set_width(mut self, value: f32) -> Self {
        self.x = value;
        self
    }

    /// Sets the `height` alias (y component).
    pub fn set_height(mut self, value: f32) -> Self {
        self.y = value;
        self
    }

    /// Sets the vector components.
    pub fn set(mut self, x: f32, y: f32) -> Self {
        self.x = x;
        self.y = y;
        self
    }

    /// Sets the vector components to the same value.
    pub fn set_scalar(mut self, scalar: f32) -> Self {
        self.x = scalar;
        self.y = scalar;
        self
    }

    /// Sets the x component.
    pub fn set_x(mut self, x: f32) -> Self {
        self.x = x;
        self
    }

    /// Sets the y component.
    pub fn set_y(mut self, y: f32) -> Self {
        self.y = y;
        self
    }

    /// Sets the component at `index` (`0` = x, `1` = y).
    ///
    /// # Panics
    /// Panics if `index` is greater than 1.
    pub fn set_component(mut self, index: u32, value: f32) -> Self {
        match index {
            0 => self.x = value,
            1 => self.y = value,
            _ => panic!("THREE.Vector2: index is out of range: {index}"),
        }
        self
    }

    /// Returns the component at `index` (`0` = x, `1` = y).
    ///
    /// # Panics
    /// Panics if `index` is greater than 1.
    pub fn get_component(&self, index: u32) -> f32 {
        match index {
            0 => self.x,
            1 => self.y,
            _ => panic!("THREE.Vector2: index is out of range: {index}"),
        }
    }

    /// Returns a copy of this vector.
    #[allow(clippy::should_implement_trait)]
    pub fn clone(&self) -> Self {
        *self
    }

    /// Copies the components of `v` into this vector.
    pub fn copy(mut self, v: &Vector2) -> Self {
        self.x = v.x;
        self.y = v.y;
        self
    }

    /// Adds `v` to this vector.
    pub fn add(mut self, v: &Vector2) -> Self {
        self.x += v.x;
        self.y += v.y;
        self
    }

    /// Adds `s` to all components.
    pub fn add_scalar(mut self, s: f32) -> Self {
        self.x += s;
        self.y += s;
        self
    }

    /// Sets this vector to `a + b`.
    pub fn add_vectors(mut self, a: &Vector2, b: &Vector2) -> Self {
        self.x = a.x + b.x;
        self.y = a.y + b.y;
        self
    }

    /// Adds `v` scaled by `s` to this vector.
    pub fn add_scaled_vector(mut self, v: &Vector2, s: f32) -> Self {
        self.x += v.x * s;
        self.y += v.y * s;
        self
    }

    /// Subtracts `v` from this vector.
    pub fn sub(mut self, v: &Vector2) -> Self {
        self.x -= v.x;
        self.y -= v.y;
        self
    }

    /// Subtracts `s` from all components.
    pub fn sub_scalar(mut self, s: f32) -> Self {
        self.x -= s;
        self.y -= s;
        self
    }

    /// Sets this vector to `a - b`.
    pub fn sub_vectors(mut self, a: &Vector2, b: &Vector2) -> Self {
        self.x = a.x - b.x;
        self.y = a.y - b.y;
        self
    }

    /// Multiplies this vector component-wise by `v`.
    pub fn multiply(mut self, v: &Vector2) -> Self {
        self.x *= v.x;
        self.y *= v.y;
        self
    }

    /// Multiplies all components by `scalar`.
    pub fn multiply_scalar(mut self, scalar: f32) -> Self {
        self.x *= scalar;
        self.y *= scalar;
        self
    }

    /// Alias of [`Vector2::multiply_scalar`].
    pub fn mul_scalar(self, scalar: f32) -> Self {
        self.multiply_scalar(scalar)
    }

    /// Alias of [`Vector2::multiply`].
    pub fn mul(self, v: &Vector2) -> Self {
        self.multiply(v)
    }

    /// Divides this vector component-wise by `v`.
    pub fn divide(mut self, v: &Vector2) -> Self {
        self.x /= v.x;
        self.y /= v.y;
        self
    }

    /// Divides all components by `scalar` (by multiplying with `1 / scalar`).
    pub fn divide_scalar(self, scalar: f32) -> Self {
        self.multiply_scalar(1.0 / scalar)
    }

    /// Alias of [`Vector2::divide`].
    pub fn div(self, v: &Vector2) -> Self {
        self.divide(v)
    }

    /// Alias of [`Vector2::divide_scalar`].
    pub fn div_scalar(self, scalar: f32) -> Self {
        self.divide_scalar(scalar)
    }

    /// Multiplies this vector (with an implicit 1 as the 3rd component) by `m`.
    pub fn apply_matrix3(mut self, m: &Matrix3) -> Self {
        let x = self.x;
        let y = self.y;
        let e = &m.elements;
        self.x = e[0] * x + e[3] * y + e[6];
        self.y = e[1] * x + e[4] * y + e[7];
        self
    }

    /// If this vector's components are greater than `v`'s, replaces them with
    /// the corresponding minimum value.
    pub fn min(mut self, v: &Vector2) -> Self {
        self.x = js_min(self.x, v.x);
        self.y = js_min(self.y, v.y);
        self
    }

    /// If this vector's components are less than `v`'s, replaces them with the
    /// corresponding maximum value.
    pub fn max(mut self, v: &Vector2) -> Self {
        self.x = js_max(self.x, v.x);
        self.y = js_max(self.y, v.y);
        self
    }

    /// Clamps this vector component-wise into `[min, max]`.
    pub fn clamp(mut self, min: &Vector2, max: &Vector2) -> Self {
        self.x = clamp(self.x, min.x, max.x);
        self.y = clamp(self.y, min.y, max.y);
        self
    }

    /// Clamps all components into `[min_val, max_val]`.
    pub fn clamp_scalar(mut self, min_val: f32, max_val: f32) -> Self {
        self.x = clamp(self.x, min_val, max_val);
        self.y = clamp(self.y, min_val, max_val);
        self
    }

    /// Clamps the vector length into `[min, max]`.
    pub fn clamp_length(self, min: f32, max: f32) -> Self {
        let length = self.length();
        self.divide_scalar(or_one(length))
            .multiply_scalar(clamp(length, min, max))
    }

    /// Rounds all components down to the nearest integer.
    pub fn floor(mut self) -> Self {
        self.x = self.x.floor();
        self.y = self.y.floor();
        self
    }

    /// Rounds all components up to the nearest integer.
    pub fn ceil(mut self) -> Self {
        self.x = self.x.ceil();
        self.y = self.y.ceil();
        self
    }

    /// Rounds all components to the nearest integer (JavaScript `Math.round`).
    pub fn round(mut self) -> Self {
        self.x = crate::math_utils::js_round(self.x);
        self.y = crate::math_utils::js_round(self.y);
        self
    }

    /// Rounds all components towards zero.
    pub fn round_to_zero(mut self) -> Self {
        self.x = self.x.trunc();
        self.y = self.y.trunc();
        self
    }

    /// Returns a copy of this vector with all components set to their absolute
    /// value.
    ///
    /// Extension: Three.js has no `Vector2.abs`.
    pub fn abs(mut self) -> Self {
        self.x = self.x.abs();
        self.y = self.y.abs();
        self
    }

    /// Returns the largest component of this vector.
    ///
    /// Extension: Three.js has no `Vector2.maxComponent`.
    pub fn max_component(&self) -> f32 {
        js_max(self.x, self.y)
    }

    /// Returns the smallest component of this vector.
    ///
    /// Extension: Three.js has no `Vector2.minComponent`.
    pub fn min_component(&self) -> f32 {
        js_min(self.x, self.y)
    }

    /// Normalizes every vector in `vectors` in place.
    ///
    /// Extension: Three.js has no `Vector2.normalizeVectors`.
    pub fn normalize_vectors(vectors: &mut [Vector2]) {
        for v in vectors {
            *v = (*v).normalize();
        }
    }

    /// Negates this vector.
    pub fn negate(mut self) -> Self {
        self.x = -self.x;
        self.y = -self.y;
        self
    }

    /// Returns the dot product of this vector and `v`.
    pub fn dot(&self, v: &Vector2) -> f32 {
        self.x * v.x + self.y * v.y
    }

    /// Returns the 2D cross product (a scalar) of this vector and `v`.
    pub fn cross(&self, v: &Vector2) -> f32 {
        self.x * v.y - self.y * v.x
    }

    /// Returns the squared Euclidean length of this vector.
    pub fn length_sq(&self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    /// Returns the Euclidean length of this vector.
    pub fn length(&self) -> f32 {
        self.length_sq().sqrt()
    }

    /// Returns the Manhattan length of this vector.
    pub fn manhattan_length(&self) -> f32 {
        self.x.abs() + self.y.abs()
    }

    /// Converts this vector to a unit vector.
    pub fn normalize(self) -> Self {
        self.divide_scalar(or_one(self.length()))
    }

    /// Returns the angle in radians with respect to the positive x-axis.
    pub fn angle(&self) -> f32 {
        (-self.y).atan2(-self.x) + PI
    }

    /// Returns the angle between this vector and `v` in radians.
    pub fn angle_to(&self, v: &Vector2) -> f32 {
        let denominator = (self.length_sq() * v.length_sq()).sqrt();
        if denominator == 0.0 {
            return FRAC_PI_2;
        }
        let theta = self.dot(v) / denominator;
        clamp(theta, -1.0, 1.0).acos()
    }

    /// Returns the Euclidean distance from this vector to `v`.
    pub fn distance_to(&self, v: &Vector2) -> f32 {
        self.distance_sq_to(v).sqrt()
    }

    /// Returns the squared Euclidean distance from this vector to `v`.
    pub fn distance_sq_to(&self, v: &Vector2) -> f32 {
        let dx = self.x - v.x;
        let dy = self.y - v.y;
        dx * dx + dy * dy
    }

    /// Alias of [`Vector2::distance_sq_to`] (upstream name `distanceToSquared`).
    pub fn distance_to_squared(&self, v: &Vector2) -> f32 {
        self.distance_sq_to(v)
    }

    /// Returns the Manhattan distance from this vector to `v`.
    pub fn manhattan_distance_to(&self, v: &Vector2) -> f32 {
        (self.x - v.x).abs() + (self.y - v.y).abs()
    }

    /// Sets this vector to the same direction but with the given `length`.
    pub fn set_length(self, length: f32) -> Self {
        self.normalize().multiply_scalar(length)
    }

    /// Linearly interpolates between this vector and `v` by `alpha`.
    pub fn lerp(mut self, v: &Vector2, alpha: f32) -> Self {
        self.x += (v.x - self.x) * alpha;
        self.y += (v.y - self.y) * alpha;
        self
    }

    /// Linearly interpolates between `v1` and `v2` by `alpha`.
    pub fn lerp_vectors(mut self, v1: &Vector2, v2: &Vector2, alpha: f32) -> Self {
        self.x = v1.x + (v2.x - v1.x) * alpha;
        self.y = v1.y + (v2.y - v1.y) * alpha;
        self
    }

    /// Returns `true` if this vector is equal to `v`.
    pub fn equals(&self, v: &Vector2) -> bool {
        *self == *v
    }

    /// Returns `true` if all components are zero.
    ///
    /// Extension: Three.js has no `Vector2.isZero`.
    #[allow(clippy::float_cmp)]
    pub fn is_zero(&self) -> bool {
        self.x == 0.0 && self.y == 0.0
    }

    /// Returns `true` if any component is `NaN`.
    ///
    /// Extension: Three.js has no `Vector2.isNan`.
    pub fn is_nan(&self) -> bool {
        self.x.is_nan() || self.y.is_nan()
    }

    /// Returns `true` if all components are finite.
    ///
    /// Extension: Three.js has no `Vector2.isFinite`.
    pub fn is_finite(&self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// Sets the components from the buffer attribute at `index`.
    pub fn from_buffer_attribute(
        mut self,
        attribute: &impl BufferAttributeView,
        index: u32,
    ) -> Self {
        self.x = attribute.get_x(index);
        self.y = attribute.get_y(index);
        self
    }

    /// Rotates this vector around `center` by `angle` radians.
    pub fn rotate_around(mut self, center: &Vector2, angle: f32) -> Self {
        let c = angle.cos();
        let s = angle.sin();
        let x = self.x - center.x;
        let y = self.y - center.y;
        self.x = x * c - y * s + center.x;
        self.y = x * s + y * c + center.y;
        self
    }

    /// Sets each component to a pseudo-random value in `[0, 1)`.
    pub fn random(mut self) -> Self {
        self.x = rand_float(0.0, 1.0);
        self.y = rand_float(0.0, 1.0);
        self
    }

    /// Writes the components into a new `[f32; 2]`.
    pub fn to_array(&self) -> [f32; 2] {
        [self.x, self.y]
    }

    /// Writes the components into `array` at `offset`.
    ///
    /// # Panics
    /// Panics if `array[offset..offset + 2]` is out of bounds.
    pub fn to_array_writable(&self, array: &mut [f32], offset: usize) {
        array[offset] = self.x;
        array[offset + 1] = self.y;
    }
}

impl From<Vector2> for Vec2 {
    fn from(v: Vector2) -> Self {
        Vec2::new(v.x, v.y)
    }
}

impl From<Vec2> for Vector2 {
    fn from(v: Vec2) -> Self {
        Self::new(v.x, v.y)
    }
}

impl From<[f32; 2]> for Vector2 {
    fn from(a: [f32; 2]) -> Self {
        Self::new(a[0], a[1])
    }
}

impl From<Vector2> for [f32; 2] {
    fn from(v: Vector2) -> Self {
        [v.x, v.y]
    }
}

impl From<(f32, f32)> for Vector2 {
    fn from(t: (f32, f32)) -> Self {
        Self::new(t.0, t.1)
    }
}

impl From<Vector2> for (f32, f32) {
    fn from(v: Vector2) -> Self {
        (v.x, v.y)
    }
}

macro_rules! impl_vector2_binary {
    ($trait:ident, $method:ident, $op:tt) => {
        impl $trait for Vector2 {
            type Output = Vector2;
            #[inline]
            fn $method(self, rhs: Vector2) -> Vector2 {
                Vector2::new(self.x $op rhs.x, self.y $op rhs.y)
            }
        }

        impl $trait<&Vector2> for Vector2 {
            type Output = Vector2;
            #[inline]
            fn $method(self, rhs: &Vector2) -> Vector2 {
                Vector2::new(self.x $op rhs.x, self.y $op rhs.y)
            }
        }

        impl $trait<Vector2> for &Vector2 {
            type Output = Vector2;
            #[inline]
            fn $method(self, rhs: Vector2) -> Vector2 {
                Vector2::new(self.x $op rhs.x, self.y $op rhs.y)
            }
        }

        impl $trait<&Vector2> for &Vector2 {
            type Output = Vector2;
            #[inline]
            fn $method(self, rhs: &Vector2) -> Vector2 {
                Vector2::new(self.x $op rhs.x, self.y $op rhs.y)
            }
        }
    };
}

impl_vector2_binary!(Add, add, +);
impl_vector2_binary!(Sub, sub, -);
impl_vector2_binary!(Mul, mul, *);
impl_vector2_binary!(Div, div, /);

impl Mul<f32> for Vector2 {
    type Output = Vector2;
    #[inline]
    fn mul(self, rhs: f32) -> Vector2 {
        Vector2::new(self.x * rhs, self.y * rhs)
    }
}

impl Mul<Vector2> for f32 {
    type Output = Vector2;
    #[inline]
    fn mul(self, rhs: Vector2) -> Vector2 {
        Vector2::new(self * rhs.x, self * rhs.y)
    }
}

impl Mul<&Vector2> for f32 {
    type Output = Vector2;
    #[inline]
    fn mul(self, rhs: &Vector2) -> Vector2 {
        Vector2::new(self * rhs.x, self * rhs.y)
    }
}

impl Mul<f32> for &Vector2 {
    type Output = Vector2;
    #[inline]
    fn mul(self, rhs: f32) -> Vector2 {
        Vector2::new(self.x * rhs, self.y * rhs)
    }
}

impl Div<f32> for Vector2 {
    type Output = Vector2;
    #[inline]
    fn div(self, rhs: f32) -> Vector2 {
        Vector2::new(self.x / rhs, self.y / rhs)
    }
}

impl Div<f32> for &Vector2 {
    type Output = Vector2;
    #[inline]
    fn div(self, rhs: f32) -> Vector2 {
        Vector2::new(self.x / rhs, self.y / rhs)
    }
}

impl Neg for Vector2 {
    type Output = Vector2;
    #[inline]
    fn neg(self) -> Vector2 {
        Vector2::new(-self.x, -self.y)
    }
}

impl Neg for &Vector2 {
    type Output = Vector2;
    #[inline]
    fn neg(self) -> Vector2 {
        Vector2::new(-self.x, -self.y)
    }
}

impl AddAssign for Vector2 {
    fn add_assign(&mut self, rhs: Vector2) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl AddAssign<&Vector2> for Vector2 {
    fn add_assign(&mut self, rhs: &Vector2) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl SubAssign for Vector2 {
    fn sub_assign(&mut self, rhs: Vector2) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl SubAssign<&Vector2> for Vector2 {
    fn sub_assign(&mut self, rhs: &Vector2) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl MulAssign<f32> for Vector2 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl MulAssign<Vector2> for Vector2 {
    fn mul_assign(&mut self, rhs: Vector2) {
        self.x *= rhs.x;
        self.y *= rhs.y;
    }
}

impl MulAssign<&Vector2> for Vector2 {
    fn mul_assign(&mut self, rhs: &Vector2) {
        self.x *= rhs.x;
        self.y *= rhs.y;
    }
}

impl DivAssign<f32> for Vector2 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
    }
}

impl DivAssign<Vector2> for Vector2 {
    fn div_assign(&mut self, rhs: Vector2) {
        self.x /= rhs.x;
        self.y /= rhs.y;
    }
}

impl DivAssign<&Vector2> for Vector2 {
    fn div_assign(&mut self, rhs: &Vector2) {
        self.x /= rhs.x;
        self.y /= rhs.y;
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, PI};

    use glam::Vec2;

    use super::*;
    use crate::math_utils::set_monte_carlo;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    fn approx_vec(a: Vector2, b: Vector2) -> bool {
        approx(a.x, b.x) && approx(a.y, b.y)
    }

    #[test]
    fn vector2_width_height_aliases() {
        let mut v = Vector2::new(1.0, 2.0);
        assert_eq!(v.width(), 1.0);
        assert_eq!(v.height(), 2.0);
        v = v.set_width(3.0);
        v = v.set_height(4.0);
        assert_eq!(v, Vector2::new(3.0, 4.0));
        assert_eq!(v.x, 3.0);
        assert_eq!(v.y, 4.0);

        // Public fields still work.
        let mut w = Vector2::ZERO;
        w.x = 5.0;
        w.y = 6.0;
        assert_eq!(w.width(), 5.0);
        assert_eq!(w.height(), 6.0);
    }

    #[test]
    fn vector2_arithmetic() {
        let a = Vector2::new(1.0, 2.0);
        let b = Vector2::new(3.0, 4.0);

        assert_eq!(a.clone().add(&b), Vector2::new(4.0, 6.0));
        assert_eq!(a.clone().add_scalar(1.0), Vector2::new(2.0, 3.0));
        assert_eq!(
            Vector2::ZERO.clone().add_vectors(&a, &b),
            Vector2::new(4.0, 6.0)
        );
        assert_eq!(
            Vector2::ZERO.clone().add_scaled_vector(&b, 2.0),
            Vector2::new(6.0, 8.0)
        );
        assert_eq!(a.clone().sub(&b), Vector2::new(-2.0, -2.0));
        assert_eq!(a.clone().sub_scalar(1.0), Vector2::new(0.0, 1.0));
        assert_eq!(a.clone().multiply(&b), Vector2::new(3.0, 8.0));
        assert_eq!(a.clone().multiply_scalar(3.0), Vector2::new(3.0, 6.0));
        assert_eq!(b.clone().divide(&a), Vector2::new(3.0, 2.0));
        assert_eq!(a.clone().divide_scalar(2.0), Vector2::new(0.5, 1.0));
        assert_eq!(a.clone().negate(), Vector2::new(-1.0, -2.0));

        assert_eq!(a + b, Vector2::new(4.0, 6.0));
        assert_eq!(a - b, Vector2::new(-2.0, -2.0));
        assert_eq!(a * b, Vector2::new(3.0, 8.0));
        assert_eq!(a * 2.0, Vector2::new(2.0, 4.0));
        assert_eq!(2.0 * a, Vector2::new(2.0, 4.0));
        assert_eq!(b / a, Vector2::new(3.0, 2.0));
        assert_eq!(-a, Vector2::new(-1.0, -2.0));
        assert_eq!(&a + &b, Vector2::new(4.0, 6.0));
    }

    #[test]
    fn vector2_dot_cross_length() {
        let a = Vector2::new(1.0, 2.0);
        let b = Vector2::new(3.0, 4.0);
        assert!(approx(a.dot(&b), 11.0));
        assert!(approx(a.cross(&b), -2.0));
        assert!(approx(a.cross(&b), -b.cross(&a)));
        assert!(approx(a.length_sq(), 5.0));
        assert!(approx(a.length(), 5.0f32.sqrt()));
        assert!(approx(a.manhattan_length(), 3.0));
        assert!(approx(a.distance_to(&b), a.distance_sq_to(&b).sqrt()));
        assert!(approx(a.distance_sq_to(&b), 8.0));
        assert!(approx(a.manhattan_distance_to(&b), 4.0));

        let mut n = a;
        n = n.normalize();
        assert!(approx(n.length(), 1.0));
        let mut z = Vector2::ZERO;
        z = z.normalize();
        assert_eq!(z, Vector2::ZERO);
        let mut l = a;
        l = l.set_length(10.0);
        assert!(approx(l.length(), 10.0));
    }

    #[test]
    fn vector2_angle_and_rotate() {
        let v = Vector2::new(1.0, 0.0);
        assert!(approx(v.angle(), 0.0));
        let v = Vector2::new(0.0, 1.0);
        assert!(approx(v.angle(), FRAC_PI_2));
        let v = Vector2::new(-1.0, 0.0);
        assert!(approx(v.angle(), PI));
        let v = Vector2::new(0.0, -1.0);
        // atan2(-y, -x) + PI = atan2(1, -0) + PI = 3PI/2.
        assert!(approx(v.angle(), 3.0 * FRAC_PI_2));

        let a = Vector2::new(1.0, 0.0);
        let b = Vector2::new(0.0, 1.0);
        assert!(approx(a.angle_to(&b), FRAC_PI_2));
        assert!(approx(a.angle_to(&a), 0.0));
        assert_eq!(Vector2::ZERO.angle_to(&Vector2::ZERO), FRAC_PI_2);

        let mut v = Vector2::new(1.0, 0.0);
        v = v.rotate_around(&Vector2::ZERO, FRAC_PI_2);
        assert!(approx_vec(v, Vector2::new(0.0, 1.0)));

        let mut v = Vector2::new(2.0, 0.0);
        v = v.rotate_around(&Vector2::new(1.0, 0.0), FRAC_PI_2);
        assert!(approx_vec(v, Vector2::new(1.0, 1.0)));
    }

    #[test]
    fn vector2_clamp_round_min_max() {
        let mut v = Vector2::new(5.0, -5.0);
        v = v.clamp(&Vector2::new(0.0, 0.0), &Vector2::new(1.0, 1.0));
        assert_eq!(v, Vector2::new(1.0, 0.0));
        let mut v = Vector2::new(5.0, -5.0);
        v = v.clamp_scalar(0.0, 1.0);
        assert_eq!(v, Vector2::new(1.0, 0.0));
        let mut v = Vector2::new(3.0, 4.0);
        v = v.clamp_length(1.0, 2.0);
        assert!(approx(v.length(), 2.0));
        let mut v = Vector2::new(0.3, 0.4);
        v = v.clamp_length(1.0, 2.0);
        assert!(approx(v.length(), 1.0));

        let mut v = Vector2::new(1.2, -1.2);
        v = v.floor();
        assert_eq!(v, Vector2::new(1.0, -2.0));
        let mut v = Vector2::new(1.2, -1.2);
        v = v.ceil();
        assert_eq!(v, Vector2::new(2.0, -1.0));
        let mut v = Vector2::new(1.5, -1.5);
        v = v.round();
        assert_eq!(v, Vector2::new(2.0, -1.0));
        let mut v = Vector2::new(1.9, -1.9);
        v = v.round_to_zero();
        assert_eq!(v, Vector2::new(1.0, -1.0));

        let mut v = Vector2::new(5.0, -5.0);
        v = v.min(&Vector2::new(1.0, 1.0));
        assert_eq!(v, Vector2::new(1.0, -5.0));
        let mut v = Vector2::new(5.0, -5.0);
        v = v.max(&Vector2::new(1.0, 1.0));
        assert_eq!(v, Vector2::new(5.0, 1.0));
    }

    #[test]
    fn vector2_from_array_to_array_roundtrip() {
        let v = Vector2::new(1.5, -2.5);
        assert_eq!(v.to_array(), [1.5, -2.5]);
        assert_eq!(Vector2::from_array(&[1.5, -2.5]), v);
        assert_eq!(Vector2::from_slice(&[1.5, -2.5]), v);
        assert_eq!(Vector2::from([1.5, -2.5]), v);
        assert_eq!(Vector2::from((1.5, -2.5)), v);

        let mut buf = [9.0f32; 4];
        v.to_array_writable(&mut buf, 2);
        assert_eq!(buf, [9.0, 9.0, 1.5, -2.5]);
        assert_eq!(Vector2::from_array_offset(&buf, 2), v);

        let g: Vec2 = v.into();
        assert_eq!(g, Vec2::new(1.5, -2.5));
        assert_eq!(Vector2::from(g), v);
        assert_eq!(Vector2::from_point2([1.5, -2.5]), v);
    }

    #[test]
    fn vector2_apply_matrix3() {
        // Column-major 3x3: x' = e0*x + e3*y + e6, y' = e1*x + e4*y + e7.
        let m = Matrix3::from_array(&[
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 20.0, 1.0,
        ]);
        let v = Vector2::new(1.0, 2.0).apply_matrix3(&m);
        assert_eq!(v, Vector2::new(11.0, 22.0));
    }

    #[test]
    fn vector2_random_is_in_range() {
        set_monte_carlo(99);
        for _ in 0..100 {
            let mut v = Vector2::ZERO;
            v = v.random();
            for c in [v.x, v.y] {
                assert!(c >= 0.0 && c < 1.0, "c={c}");
            }
        }
    }

    #[test]
    fn vector2_misc() {
        assert!(Vector2::ZERO.is_zero());
        assert!(!Vector2::new(0.0, 1.0).is_zero());
        assert!(Vector2::NAN.is_nan());
        assert!(Vector2::ZERO.is_finite());
        assert!(!Vector2::INFINITY.is_finite());
        assert!(Vector2::new(1.0, 2.0).equals(&Vector2::new(1.0, 2.0)));
        assert!(!Vector2::new(1.0, 2.0).equals(&Vector2::new(1.0, 3.0)));

        let mut v = Vector2::ZERO;
        v = v.set_component(0, 1.0).set_component(1, 2.0);
        assert_eq!(v.get_component(0), 1.0);
        assert_eq!(v.get_component(1), 2.0);
        assert_eq!(v.x(), 1.0);
        assert_eq!(v.y(), 2.0);

        let mut v = Vector2::new(1.0, 2.0);
        v = v.lerp(&Vector2::new(3.0, 4.0), 0.5);
        assert_eq!(v, Vector2::new(2.0, 3.0));
        let mut v = Vector2::ZERO;
        v = v.lerp_vectors(&Vector2::new(0.0, 0.0), &Vector2::new(10.0, 20.0), 0.5);
        assert_eq!(v, Vector2::new(5.0, 10.0));

        // set_scalar / new_scalar
        assert_eq!(Vector2::new_scalar(3.0), Vector2::new(3.0, 3.0));
        let mut v = Vector2::ZERO;
        v = v.set_scalar(4.0);
        assert_eq!(v, Vector2::new(4.0, 4.0));
    }

    #[test]
    #[should_panic(expected = "index is out of range")]
    fn vector2_component_out_of_range() {
        let _ = Vector2::ZERO.get_component(2);
    }

    #[test]
    fn vector2_abs_max_min_normalize_vectors() {
        assert_eq!(Vector2::new(-1.0, 2.0).abs(), Vector2::new(1.0, 2.0));
        assert_eq!(Vector2::new(1.0, 5.0).max_component(), 5.0);
        assert_eq!(Vector2::new(1.0, 5.0).min_component(), 1.0);
        assert_eq!(Vector2::new(-1.0, -5.0).max_component(), -1.0);
        assert_eq!(Vector2::new(-1.0, -5.0).min_component(), -5.0);

        let mut vs = [Vector2::new(3.0, 4.0), Vector2::ZERO];
        Vector2::normalize_vectors(&mut vs);
        assert!(approx(vs[0].length(), 1.0));
        assert_eq!(vs[1], Vector2::ZERO);
    }
}
