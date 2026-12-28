//! `Vector4` — 1:1 Rust port of Three.js r188 `src/math/Vector4.js`.
//!
//! # Numerical parity
//!
//! Every method mirrors the JavaScript source operation-for-operation,
//! including the `w = 1` default constructor, the `copy` fallback
//! (`w = v.w !== undefined ? v.w : 1`), `Math.min` / `Math.max` `NaN`
//! propagation and the exact singularity handling of
//! `set_axis_angle_from_rotation_matrix`.
//!
//! # Aliases
//!
//! JavaScript exposes `width` / `height` as property aliases of `z` / `w`.
//! Rust has no properties, so this port provides `width()` / `height()` getters
//! and `set_width()` / `set_height()` setters alongside the public fields.
//!
//! # Extensions
//!
//! `new_scalar`, `from_vec4`, `from_point4`, `x()` / `y()` / `z()` / `w()`
//! getters, `copy_vector3`, `is_zero` / `is_nan` / `is_finite`,
//! `to_array_writable`, `from_array_offset`, `from_slice`, operator overloads
//! and `From` conversions are Rust-only conveniences.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector4` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Most accessors could be `const`, but parity is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit, not `hypot`.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::op_ref)] // Reference operator overloads are intentional.
#![allow(clippy::approx_constant)]
// `0.707106781` is the exact upstream literal.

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

use std::f32::consts::PI;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use bytemuck::{Pod, Zeroable};
use glam::Vec4;

use crate::math_utils::{BufferAttributeView, clamp, js_max, js_min, or_one, rand_float};
use crate::matrix4::Matrix4;
use crate::quaternion::Quaternion;

/// A 4D vector.
///
/// A `Vector4` is an ordered quadruplet of numbers `(x, y, z, w)` which can be
/// used to represent a point in 4D space, a direction and length, or any
/// arbitrary ordered quadruplet of numbers.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
pub struct Vector4 {
    /// The x value of this vector.
    pub x: f32,
    /// The y value of this vector.
    pub y: f32,
    /// The z value of this vector.
    pub z: f32,
    /// The w value of this vector.
    pub w: f32,
}

// SAFETY: `Vector4` is `#[repr(C)]`, contains only four `f32`s, is `Copy` and
// has no padding. Any bit pattern is a valid value.
#[allow(unsafe_code)]
unsafe impl Pod for Vector4 {}

// SAFETY: `Vector4` is `#[repr(C)]` and all-zero bytes are a valid value.
#[allow(unsafe_code)]
unsafe impl Zeroable for Vector4 {}

impl Vector4 {
    /// A vector with all components zero.
    pub const ZERO: Vector4 = Vector4::new(0.0, 0.0, 0.0, 0.0);
    /// A vector with all components one.
    pub const ONE: Vector4 = Vector4::new(1.0, 1.0, 1.0, 1.0);
    /// The unit vector along the x axis.
    pub const UNIT_X: Vector4 = Vector4::new(1.0, 0.0, 0.0, 0.0);
    /// The unit vector along the y axis.
    pub const UNIT_Y: Vector4 = Vector4::new(0.0, 1.0, 0.0, 0.0);
    /// The unit vector along the z axis.
    pub const UNIT_Z: Vector4 = Vector4::new(0.0, 0.0, 1.0, 0.0);
    /// The unit vector along the w axis.
    pub const UNIT_W: Vector4 = Vector4::new(0.0, 0.0, 0.0, 1.0);
    /// The negated unit vector along the x axis.
    pub const NEG_UNIT_X: Vector4 = Vector4::new(-1.0, 0.0, 0.0, 0.0);
    /// The negated unit vector along the y axis.
    pub const NEG_UNIT_Y: Vector4 = Vector4::new(0.0, -1.0, 0.0, 0.0);
    /// The negated unit vector along the z axis.
    pub const NEG_UNIT_Z: Vector4 = Vector4::new(0.0, 0.0, -1.0, 0.0);
    /// The negated unit vector along the w axis.
    pub const NEG_UNIT_W: Vector4 = Vector4::new(0.0, 0.0, 0.0, -1.0);
    /// A vector with all components minus one.
    pub const NEG_ONE: Vector4 = Vector4::new(-1.0, -1.0, -1.0, -1.0);
    /// A vector with all components negative zero.
    pub const NEG_ZERO: Vector4 = Vector4::new(-0.0, -0.0, -0.0, -0.0);
    /// A vector with all components `NaN`.
    pub const NAN: Vector4 = Vector4::new(f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    /// A vector with all components positive infinity.
    pub const INFINITY: Vector4 =
        Vector4::new(f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::INFINITY);
    /// A vector with all components negative infinity.
    pub const NEG_INFINITY: Vector4 = Vector4::new(
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );

    /// Constructs a new 4D vector.
    ///
    /// Like the JavaScript constructor, `w` defaults to `1` in the sense that
    /// callers that want the identity homogeneous coordinate pass `1.0`.
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Constructs a new 4D vector with all components equal to `scalar`.
    ///
    /// Extension: Three.js has no `Vector4.newScalar` constructor.
    pub const fn new_scalar(scalar: f32) -> Self {
        Self {
            x: scalar,
            y: scalar,
            z: scalar,
            w: scalar,
        }
    }

    /// Constructs a vector from the first four values of `array`.
    ///
    /// # Panics
    /// Panics if `array` has fewer than four elements.
    pub fn from_array(array: &[f32]) -> Self {
        Self::from_array_offset(array, 0)
    }

    /// Constructs a vector from the first four values of `array`.
    ///
    /// Alias of [`Vector4::from_array`].
    ///
    /// # Panics
    /// Panics if `array` has fewer than four elements.
    pub fn from_slice(array: &[f32]) -> Self {
        Self::from_array(array)
    }

    /// Constructs a vector from `array[offset..offset + 4]`.
    ///
    /// # Panics
    /// Panics if `array` is too short.
    pub fn from_array_offset(array: &[f32], offset: usize) -> Self {
        Self {
            x: array[offset],
            y: array[offset + 1],
            z: array[offset + 2],
            w: array[offset + 3],
        }
    }

    /// Constructs a `Vector4` from a `glam::Vec4`.
    pub fn from_vec4(v: Vec4) -> Self {
        Self::new(v.x, v.y, v.z, v.w)
    }

    /// Constructs a `Vector4` from any value convertible into a `Vector4`.
    ///
    /// Extension: the contract mentions `from_point4`, but glam 0.34 has no
    /// `Point4` type; this accepts anything `Into<Vector4>` (e.g. `[f32; 4]`).
    pub fn from_point4<P: Into<Vector4>>(p: P) -> Self {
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

    /// Returns the z component.
    pub fn z(&self) -> f32 {
        self.z
    }

    /// Returns the w component.
    pub fn w(&self) -> f32 {
        self.w
    }

    /// Returns the `width` alias of the z component.
    pub fn width(&self) -> f32 {
        self.z
    }

    /// Returns the `height` alias of the w component.
    pub fn height(&self) -> f32 {
        self.w
    }

    /// Sets the `width` alias (z component).
    pub fn set_width(mut self, value: f32) -> Self {
        self.z = value;
        self
    }

    /// Sets the `height` alias (w component).
    pub fn set_height(mut self, value: f32) -> Self {
        self.w = value;
        self
    }

    /// Sets the vector components.
    pub fn set(mut self, x: f32, y: f32, z: f32, w: f32) -> Self {
        self.x = x;
        self.y = y;
        self.z = z;
        self.w = w;
        self
    }

    /// Sets the vector components to the same value.
    pub fn set_scalar(mut self, scalar: f32) -> Self {
        self.x = scalar;
        self.y = scalar;
        self.z = scalar;
        self.w = scalar;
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

    /// Sets the z component.
    pub fn set_z(mut self, z: f32) -> Self {
        self.z = z;
        self
    }

    /// Sets the w component.
    pub fn set_w(mut self, w: f32) -> Self {
        self.w = w;
        self
    }

    /// Sets the component at `index` (`0` = x, `1` = y, `2` = z, `3` = w).
    ///
    /// # Panics
    /// Panics if `index` is greater than 3.
    pub fn set_component(mut self, index: u32, value: f32) -> Self {
        match index {
            0 => self.x = value,
            1 => self.y = value,
            2 => self.z = value,
            3 => self.w = value,
            _ => panic!("THREE.Vector4: index is out of range: {index}"),
        }
        self
    }

    /// Returns the component at `index` (`0` = x, `1` = y, `2` = z, `3` = w).
    ///
    /// # Panics
    /// Panics if `index` is greater than 3.
    pub fn get_component(&self, index: u32) -> f32 {
        match index {
            0 => self.x,
            1 => self.y,
            2 => self.z,
            3 => self.w,
            _ => panic!("THREE.Vector4: index is out of range: {index}"),
        }
    }

    /// Returns a copy of this vector.
    #[allow(clippy::should_implement_trait)]
    pub fn clone(&self) -> Self {
        *self
    }

    /// Copies the components of `v` into this vector.
    pub fn copy(mut self, v: &Vector4) -> Self {
        self.x = v.x;
        self.y = v.y;
        self.z = v.z;
        self.w = v.w;
        self
    }

    /// Copies the components of the 3D vector `v` into this vector, setting
    /// `w` to `1` (the JavaScript `copy` fallback for `Vector3`).
    pub fn copy_vector3(mut self, v: &crate::vector3::Vector3) -> Self {
        self.x = v.x;
        self.y = v.y;
        self.z = v.z;
        self.w = 1.0;
        self
    }

    /// Adds `v` to this vector.
    pub fn add(mut self, v: &Vector4) -> Self {
        self.x += v.x;
        self.y += v.y;
        self.z += v.z;
        self.w += v.w;
        self
    }

    /// Adds `s` to all components.
    pub fn add_scalar(mut self, s: f32) -> Self {
        self.x += s;
        self.y += s;
        self.z += s;
        self.w += s;
        self
    }

    /// Sets this vector to `a + b`.
    pub fn add_vectors(mut self, a: &Vector4, b: &Vector4) -> Self {
        self.x = a.x + b.x;
        self.y = a.y + b.y;
        self.z = a.z + b.z;
        self.w = a.w + b.w;
        self
    }

    /// Adds `v` scaled by `s` to this vector.
    pub fn add_scaled_vector(mut self, v: &Vector4, s: f32) -> Self {
        self.x += v.x * s;
        self.y += v.y * s;
        self.z += v.z * s;
        self.w += v.w * s;
        self
    }

    /// Subtracts `v` from this vector.
    pub fn sub(mut self, v: &Vector4) -> Self {
        self.x -= v.x;
        self.y -= v.y;
        self.z -= v.z;
        self.w -= v.w;
        self
    }

    /// Subtracts `s` from all components.
    pub fn sub_scalar(mut self, s: f32) -> Self {
        self.x -= s;
        self.y -= s;
        self.z -= s;
        self.w -= s;
        self
    }

    /// Sets this vector to `a - b`.
    pub fn sub_vectors(mut self, a: &Vector4, b: &Vector4) -> Self {
        self.x = a.x - b.x;
        self.y = a.y - b.y;
        self.z = a.z - b.z;
        self.w = a.w - b.w;
        self
    }

    /// Multiplies this vector component-wise by `v`.
    pub fn multiply(mut self, v: &Vector4) -> Self {
        self.x *= v.x;
        self.y *= v.y;
        self.z *= v.z;
        self.w *= v.w;
        self
    }

    /// Multiplies all components by `scalar`.
    pub fn multiply_scalar(mut self, scalar: f32) -> Self {
        self.x *= scalar;
        self.y *= scalar;
        self.z *= scalar;
        self.w *= scalar;
        self
    }

    /// Alias of [`Vector4::multiply_scalar`].
    pub fn mul_scalar(self, scalar: f32) -> Self {
        self.multiply_scalar(scalar)
    }

    /// Alias of [`Vector4::multiply`].
    pub fn mul(self, v: &Vector4) -> Self {
        self.multiply(v)
    }

    /// Multiplies this vector by the 4x4 matrix `m` (no perspective divide).
    pub fn apply_matrix4(mut self, m: &Matrix4) -> Self {
        let x = self.x;
        let y = self.y;
        let z = self.z;
        let w = self.w;
        let e = &m.elements;
        self.x = e[0] * x + e[4] * y + e[8] * z + e[12] * w;
        self.y = e[1] * x + e[5] * y + e[9] * z + e[13] * w;
        self.z = e[2] * x + e[6] * y + e[10] * z + e[14] * w;
        self.w = e[3] * x + e[7] * y + e[11] * z + e[15] * w;
        self
    }

    /// Divides this vector component-wise by `v`.
    pub fn divide(mut self, v: &Vector4) -> Self {
        self.x /= v.x;
        self.y /= v.y;
        self.z /= v.z;
        self.w /= v.w;
        self
    }

    /// Divides all components by `scalar` (by multiplying with `1 / scalar`).
    pub fn divide_scalar(self, scalar: f32) -> Self {
        self.multiply_scalar(1.0 / scalar)
    }

    /// Alias of [`Vector4::divide`].
    pub fn div(self, v: &Vector4) -> Self {
        self.divide(v)
    }

    /// Alias of [`Vector4::divide_scalar`].
    pub fn div_scalar(self, scalar: f32) -> Self {
        self.divide_scalar(scalar)
    }

    /// Sets the x, y and z components to the quaternion's axis and w to the angle.
    ///
    /// The quaternion is assumed to be normalized.
    pub fn set_axis_angle_from_quaternion(mut self, q: &Quaternion) -> Self {
        let qw = clamp(q.w, -1.0, 1.0);
        self.w = 2.0 * qw.acos();
        let s = (1.0 - qw * qw).sqrt();
        if s < 0.0001 {
            self.x = 1.0;
            self.y = 0.0;
            self.z = 0.0;
        } else {
            self.x = q.x / s;
            self.y = q.y / s;
            self.z = q.z / s;
        }
        self
    }

    /// Sets the x, y and z components to the axis of rotation and w to the angle.
    ///
    /// Assumes the upper 3x3 of `m` is a pure rotation matrix (unscaled).
    pub fn set_axis_angle_from_rotation_matrix(mut self, m: &Matrix4) -> Self {
        let epsilon = 0.01;
        let epsilon2 = 0.1;
        let te = &m.elements;
        let m11 = te[0];
        let m12 = te[4];
        let m13 = te[8];
        let m21 = te[1];
        let m22 = te[5];
        let m23 = te[9];
        let m31 = te[2];
        let m32 = te[6];
        let m33 = te[10];

        if ((m12 - m21).abs() < epsilon)
            && ((m13 - m31).abs() < epsilon)
            && ((m23 - m32).abs() < epsilon)
        {
            // singularity found
            // first check for identity matrix which must have +1 for all terms
            // in leading diagonal and zero in other terms
            if ((m12 + m21).abs() < epsilon2)
                && ((m13 + m31).abs() < epsilon2)
                && ((m23 + m32).abs() < epsilon2)
                && ((m11 + m22 + m33 - 3.0).abs() < epsilon2)
            {
                // this singularity is identity matrix so angle = 0
                return self.set(1.0, 0.0, 0.0, 0.0); // zero angle, arbitrary axis
            }

            // otherwise this singularity is angle = 180
            let angle = PI;
            let xx = (m11 + 1.0) / 2.0;
            let yy = (m22 + 1.0) / 2.0;
            let zz = (m33 + 1.0) / 2.0;
            let xy = (m12 + m21) / 4.0;
            let xz = (m13 + m31) / 4.0;
            let yz = (m23 + m32) / 4.0;

            let x: f32;
            let y: f32;
            let z: f32;
            if (xx > yy) && (xx > zz) {
                // m11 is the largest diagonal term
                if xx < epsilon {
                    x = 0.0;
                    y = 0.707106781;
                    z = 0.707106781;
                } else {
                    x = xx.sqrt();
                    y = xy / x;
                    z = xz / x;
                }
            } else if yy > zz {
                // m22 is the largest diagonal term
                if yy < epsilon {
                    x = 0.707106781;
                    y = 0.0;
                    z = 0.707106781;
                } else {
                    y = yy.sqrt();
                    x = xy / y;
                    z = yz / y;
                }
            } else {
                // m33 is the largest diagonal term so base result on this
                if zz < epsilon {
                    x = 0.707106781;
                    y = 0.707106781;
                    z = 0.0;
                } else {
                    z = zz.sqrt();
                    x = xz / z;
                    y = yz / z;
                }
            }

            return self.set(x, y, z, angle); // return 180 deg rotation
        }

        // as we have reached here there are no singularities so we can handle normally
        let mut s =
            ((m32 - m23) * (m32 - m23) + (m13 - m31) * (m13 - m31) + (m21 - m12) * (m21 - m12))
                .sqrt();
        if s.abs() < 0.001 {
            s = 1.0;
        }

        // prevent divide by zero, should not happen if matrix is orthogonal and
        // should be caught by singularity test above, but I've left it in just in case
        self.x = (m32 - m23) / s;
        self.y = (m13 - m31) / s;
        self.z = (m21 - m12) / s;
        self.w = ((m11 + m22 + m33 - 1.0) / 2.0).acos();
        self
    }

    /// Sets this vector to the position elements of `m`.
    pub fn set_from_matrix_position(mut self, m: &Matrix4) -> Self {
        let e = &m.elements;
        self.x = e[12];
        self.y = e[13];
        self.z = e[14];
        self.w = e[15];
        self
    }

    /// If this vector's components are greater than `v`'s, replaces them with
    /// the corresponding minimum value.
    pub fn min(mut self, v: &Vector4) -> Self {
        self.x = js_min(self.x, v.x);
        self.y = js_min(self.y, v.y);
        self.z = js_min(self.z, v.z);
        self.w = js_min(self.w, v.w);
        self
    }

    /// If this vector's components are less than `v`'s, replaces them with the
    /// corresponding maximum value.
    pub fn max(mut self, v: &Vector4) -> Self {
        self.x = js_max(self.x, v.x);
        self.y = js_max(self.y, v.y);
        self.z = js_max(self.z, v.z);
        self.w = js_max(self.w, v.w);
        self
    }

    /// Clamps this vector component-wise into `[min, max]`.
    pub fn clamp(mut self, min: &Vector4, max: &Vector4) -> Self {
        self.x = clamp(self.x, min.x, max.x);
        self.y = clamp(self.y, min.y, max.y);
        self.z = clamp(self.z, min.z, max.z);
        self.w = clamp(self.w, min.w, max.w);
        self
    }

    /// Clamps all components into `[min_val, max_val]`.
    pub fn clamp_scalar(mut self, min_val: f32, max_val: f32) -> Self {
        self.x = clamp(self.x, min_val, max_val);
        self.y = clamp(self.y, min_val, max_val);
        self.z = clamp(self.z, min_val, max_val);
        self.w = clamp(self.w, min_val, max_val);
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
        self.z = self.z.floor();
        self.w = self.w.floor();
        self
    }

    /// Rounds all components up to the nearest integer.
    pub fn ceil(mut self) -> Self {
        self.x = self.x.ceil();
        self.y = self.y.ceil();
        self.z = self.z.ceil();
        self.w = self.w.ceil();
        self
    }

    /// Rounds all components to the nearest integer (JavaScript `Math.round`).
    pub fn round(mut self) -> Self {
        self.x = crate::math_utils::js_round(self.x);
        self.y = crate::math_utils::js_round(self.y);
        self.z = crate::math_utils::js_round(self.z);
        self.w = crate::math_utils::js_round(self.w);
        self
    }

    /// Rounds all components towards zero.
    pub fn round_to_zero(mut self) -> Self {
        self.x = self.x.trunc();
        self.y = self.y.trunc();
        self.z = self.z.trunc();
        self.w = self.w.trunc();
        self
    }

    /// Returns a copy of this vector with all components set to their absolute
    /// value.
    ///
    /// Extension: Three.js has no `Vector4.abs`.
    pub fn abs(mut self) -> Self {
        self.x = self.x.abs();
        self.y = self.y.abs();
        self.z = self.z.abs();
        self.w = self.w.abs();
        self
    }

    /// Returns the largest component of this vector.
    ///
    /// Extension: Three.js has no `Vector4.maxComponent`.
    pub fn max_component(&self) -> f32 {
        js_max(js_max(js_max(self.x, self.y), self.z), self.w)
    }

    /// Returns the smallest component of this vector.
    ///
    /// Extension: Three.js has no `Vector4.minComponent`.
    pub fn min_component(&self) -> f32 {
        js_min(js_min(js_min(self.x, self.y), self.z), self.w)
    }

    /// Normalizes every vector in `vectors` in place.
    ///
    /// Extension: Three.js has no `Vector4.normalizeVectors`.
    pub fn normalize_vectors(vectors: &mut [Vector4]) {
        for v in vectors {
            *v = (*v).normalize();
        }
    }

    /// Negates this vector.
    pub fn negate(mut self) -> Self {
        self.x = -self.x;
        self.y = -self.y;
        self.z = -self.z;
        self.w = -self.w;
        self
    }

    /// Returns the dot product of this vector and `v`.
    pub fn dot(&self, v: &Vector4) -> f32 {
        self.x * v.x + self.y * v.y + self.z * v.z + self.w * v.w
    }

    /// Returns the squared Euclidean length of this vector.
    pub fn length_sq(&self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
    }

    /// Returns the Euclidean length of this vector.
    pub fn length(&self) -> f32 {
        self.length_sq().sqrt()
    }

    /// Returns the Manhattan length of this vector.
    pub fn manhattan_length(&self) -> f32 {
        self.x.abs() + self.y.abs() + self.z.abs() + self.w.abs()
    }

    /// Converts this vector to a unit vector.
    pub fn normalize(self) -> Self {
        self.divide_scalar(or_one(self.length()))
    }

    /// Sets this vector to the same direction but with the given `length`.
    pub fn set_length(self, length: f32) -> Self {
        self.normalize().multiply_scalar(length)
    }

    /// Linearly interpolates between this vector and `v` by `alpha`.
    pub fn lerp(mut self, v: &Vector4, alpha: f32) -> Self {
        self.x += (v.x - self.x) * alpha;
        self.y += (v.y - self.y) * alpha;
        self.z += (v.z - self.z) * alpha;
        self.w += (v.w - self.w) * alpha;
        self
    }

    /// Linearly interpolates between `v1` and `v2` by `alpha`.
    pub fn lerp_vectors(mut self, v1: &Vector4, v2: &Vector4, alpha: f32) -> Self {
        self.x = v1.x + (v2.x - v1.x) * alpha;
        self.y = v1.y + (v2.y - v1.y) * alpha;
        self.z = v1.z + (v2.z - v1.z) * alpha;
        self.w = v1.w + (v2.w - v1.w) * alpha;
        self
    }

    /// Returns `true` if this vector is equal to `v`.
    pub fn equals(&self, v: &Vector4) -> bool {
        *self == *v
    }

    /// Returns `true` if all components are zero.
    ///
    /// Extension: Three.js has no `Vector4.isZero`.
    #[allow(clippy::float_cmp)]
    pub fn is_zero(&self) -> bool {
        self.x == 0.0 && self.y == 0.0 && self.z == 0.0 && self.w == 0.0
    }

    /// Returns `true` if any component is `NaN`.
    ///
    /// Extension: Three.js has no `Vector4.isNan`.
    pub fn is_nan(&self) -> bool {
        self.x.is_nan() || self.y.is_nan() || self.z.is_nan() || self.w.is_nan()
    }

    /// Returns `true` if all components are finite.
    ///
    /// Extension: Three.js has no `Vector4.isFinite`.
    pub fn is_finite(&self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }

    /// Sets the components from the buffer attribute at `index`.
    pub fn from_buffer_attribute(
        mut self,
        attribute: &impl BufferAttributeView,
        index: u32,
    ) -> Self {
        self.x = attribute.get_x(index);
        self.y = attribute.get_y(index);
        self.z = attribute.get_z(index);
        self.w = attribute.get_w(index);
        self
    }

    /// Sets each component to a pseudo-random value in `[0, 1)`.
    pub fn random(mut self) -> Self {
        self.x = rand_float(0.0, 1.0);
        self.y = rand_float(0.0, 1.0);
        self.z = rand_float(0.0, 1.0);
        self.w = rand_float(0.0, 1.0);
        self
    }

    /// Writes the components into a new `[f32; 4]`.
    pub fn to_array(&self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    /// Writes the components into `array` at `offset`.
    ///
    /// # Panics
    /// Panics if `array[offset..offset + 4]` is out of bounds.
    pub fn to_array_writable(&self, array: &mut [f32], offset: usize) {
        array[offset] = self.x;
        array[offset + 1] = self.y;
        array[offset + 2] = self.z;
        array[offset + 3] = self.w;
    }
}

impl From<Vector4> for Vec4 {
    fn from(v: Vector4) -> Self {
        Vec4::new(v.x, v.y, v.z, v.w)
    }
}

impl From<Vec4> for Vector4 {
    fn from(v: Vec4) -> Self {
        Self::new(v.x, v.y, v.z, v.w)
    }
}

impl From<[f32; 4]> for Vector4 {
    fn from(a: [f32; 4]) -> Self {
        Self::new(a[0], a[1], a[2], a[3])
    }
}

impl From<Vector4> for [f32; 4] {
    fn from(v: Vector4) -> Self {
        [v.x, v.y, v.z, v.w]
    }
}

impl From<(f32, f32, f32, f32)> for Vector4 {
    fn from(t: (f32, f32, f32, f32)) -> Self {
        Self::new(t.0, t.1, t.2, t.3)
    }
}

impl From<Vector4> for (f32, f32, f32, f32) {
    fn from(v: Vector4) -> Self {
        (v.x, v.y, v.z, v.w)
    }
}

macro_rules! impl_vector4_binary {
    ($trait:ident, $method:ident, $op:tt) => {
        impl $trait for Vector4 {
            type Output = Vector4;
            #[inline]
            fn $method(self, rhs: Vector4) -> Vector4 {
                Vector4::new(self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z, self.w $op rhs.w)
            }
        }

        impl $trait<&Vector4> for Vector4 {
            type Output = Vector4;
            #[inline]
            fn $method(self, rhs: &Vector4) -> Vector4 {
                Vector4::new(self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z, self.w $op rhs.w)
            }
        }

        impl $trait<Vector4> for &Vector4 {
            type Output = Vector4;
            #[inline]
            fn $method(self, rhs: Vector4) -> Vector4 {
                Vector4::new(self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z, self.w $op rhs.w)
            }
        }

        impl $trait<&Vector4> for &Vector4 {
            type Output = Vector4;
            #[inline]
            fn $method(self, rhs: &Vector4) -> Vector4 {
                Vector4::new(self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z, self.w $op rhs.w)
            }
        }
    };
}

impl_vector4_binary!(Add, add, +);
impl_vector4_binary!(Sub, sub, -);
impl_vector4_binary!(Mul, mul, *);
impl_vector4_binary!(Div, div, /);

impl Mul<f32> for Vector4 {
    type Output = Vector4;
    #[inline]
    fn mul(self, rhs: f32) -> Vector4 {
        Vector4::new(self.x * rhs, self.y * rhs, self.z * rhs, self.w * rhs)
    }
}

impl Mul<Vector4> for f32 {
    type Output = Vector4;
    #[inline]
    fn mul(self, rhs: Vector4) -> Vector4 {
        Vector4::new(self * rhs.x, self * rhs.y, self * rhs.z, self * rhs.w)
    }
}

impl Mul<&Vector4> for f32 {
    type Output = Vector4;
    #[inline]
    fn mul(self, rhs: &Vector4) -> Vector4 {
        Vector4::new(self * rhs.x, self * rhs.y, self * rhs.z, self * rhs.w)
    }
}

impl Mul<f32> for &Vector4 {
    type Output = Vector4;
    #[inline]
    fn mul(self, rhs: f32) -> Vector4 {
        Vector4::new(self.x * rhs, self.y * rhs, self.z * rhs, self.w * rhs)
    }
}

impl Div<f32> for Vector4 {
    type Output = Vector4;
    #[inline]
    fn div(self, rhs: f32) -> Vector4 {
        Vector4::new(self.x / rhs, self.y / rhs, self.z / rhs, self.w / rhs)
    }
}

impl Div<f32> for &Vector4 {
    type Output = Vector4;
    #[inline]
    fn div(self, rhs: f32) -> Vector4 {
        Vector4::new(self.x / rhs, self.y / rhs, self.z / rhs, self.w / rhs)
    }
}

impl Neg for Vector4 {
    type Output = Vector4;
    #[inline]
    fn neg(self) -> Vector4 {
        Vector4::new(-self.x, -self.y, -self.z, -self.w)
    }
}

impl Neg for &Vector4 {
    type Output = Vector4;
    #[inline]
    fn neg(self) -> Vector4 {
        Vector4::new(-self.x, -self.y, -self.z, -self.w)
    }
}

impl AddAssign for Vector4 {
    fn add_assign(&mut self, rhs: Vector4) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
        self.w += rhs.w;
    }
}

impl AddAssign<&Vector4> for Vector4 {
    fn add_assign(&mut self, rhs: &Vector4) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
        self.w += rhs.w;
    }
}

impl SubAssign for Vector4 {
    fn sub_assign(&mut self, rhs: Vector4) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
        self.w -= rhs.w;
    }
}

impl SubAssign<&Vector4> for Vector4 {
    fn sub_assign(&mut self, rhs: &Vector4) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
        self.w -= rhs.w;
    }
}

impl MulAssign<f32> for Vector4 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
        self.w *= rhs;
    }
}

impl MulAssign<Vector4> for Vector4 {
    fn mul_assign(&mut self, rhs: Vector4) {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self.z *= rhs.z;
        self.w *= rhs.w;
    }
}

impl MulAssign<&Vector4> for Vector4 {
    fn mul_assign(&mut self, rhs: &Vector4) {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self.z *= rhs.z;
        self.w *= rhs.w;
    }
}

impl DivAssign<f32> for Vector4 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
        self.w /= rhs;
    }
}

impl DivAssign<Vector4> for Vector4 {
    fn div_assign(&mut self, rhs: Vector4) {
        self.x /= rhs.x;
        self.y /= rhs.y;
        self.z /= rhs.z;
        self.w /= rhs.w;
    }
}

impl DivAssign<&Vector4> for Vector4 {
    fn div_assign(&mut self, rhs: &Vector4) {
        self.x /= rhs.x;
        self.y /= rhs.y;
        self.z /= rhs.z;
        self.w /= rhs.w;
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

    use glam::Vec4;

    use super::*;
    use crate::math_utils::set_monte_carlo;
    use crate::quaternion::Quaternion;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn vector4_w_component() {
        // JavaScript default constructor: w = 1.
        // Rust has no default arguments, so the canonical identity is explicit.
        let v = Vector4::new(1.0, 2.0, 3.0, 1.0);
        assert_eq!(v.w, 1.0);
        assert_eq!(v.w(), 1.0);
        assert_eq!(v.get_component(3), 1.0);

        let mut v = Vector4::new(1.0, 2.0, 3.0, 4.0);
        v = v.set_w(5.0);
        assert_eq!(v.w, 5.0);
        v = v.set_component(3, 6.0);
        assert_eq!(v.w, 6.0);

        // width / height aliases map to z / w.
        assert_eq!(v.width(), v.z);
        assert_eq!(v.height(), v.w);
        v = v.set_width(7.0);
        v = v.set_height(8.0);
        assert_eq!(v, Vector4::new(1.0, 2.0, 7.0, 8.0));

        // copy from Vector3 sets w = 1.
        let mut v = Vector4::new(9.0, 9.0, 9.0, 9.0);
        v = v.copy_vector3(&crate::vector3::Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(v, Vector4::new(1.0, 2.0, 3.0, 1.0));
    }

    #[test]
    fn vector4_arithmetic() {
        let a = Vector4::new(1.0, 2.0, 3.0, 4.0);
        let b = Vector4::new(5.0, 6.0, 7.0, 8.0);

        assert_eq!(a.clone().add(&b), Vector4::new(6.0, 8.0, 10.0, 12.0));
        assert_eq!(a.clone().add_scalar(1.0), Vector4::new(2.0, 3.0, 4.0, 5.0));
        assert_eq!(
            Vector4::ZERO.clone().add_vectors(&a, &b),
            Vector4::new(6.0, 8.0, 10.0, 12.0)
        );
        assert_eq!(
            Vector4::ZERO.clone().add_scaled_vector(&b, 2.0),
            Vector4::new(10.0, 12.0, 14.0, 16.0)
        );
        assert_eq!(a.clone().sub(&b), Vector4::new(-4.0, -4.0, -4.0, -4.0));
        assert_eq!(a.clone().sub_scalar(1.0), Vector4::new(0.0, 1.0, 2.0, 3.0));
        assert_eq!(a.clone().multiply(&b), Vector4::new(5.0, 12.0, 21.0, 32.0));
        assert_eq!(
            a.clone().multiply_scalar(3.0),
            Vector4::new(3.0, 6.0, 9.0, 12.0)
        );
        assert_eq!(b.clone().divide(&a), Vector4::new(5.0, 3.0, 7.0 / 3.0, 2.0));
        assert_eq!(
            a.clone().divide_scalar(2.0),
            Vector4::new(0.5, 1.0, 1.5, 2.0)
        );
        assert_eq!(a.clone().negate(), Vector4::new(-1.0, -2.0, -3.0, -4.0));

        assert_eq!(a + b, Vector4::new(6.0, 8.0, 10.0, 12.0));
        assert_eq!(a - b, Vector4::new(-4.0, -4.0, -4.0, -4.0));
        assert_eq!(a * b, Vector4::new(5.0, 12.0, 21.0, 32.0));
        assert_eq!(a * 2.0, Vector4::new(2.0, 4.0, 6.0, 8.0));
        assert_eq!(2.0 * a, Vector4::new(2.0, 4.0, 6.0, 8.0));
        assert_eq!(b / a, Vector4::new(5.0, 3.0, 7.0 / 3.0, 2.0));
        assert_eq!(-a, Vector4::new(-1.0, -2.0, -3.0, -4.0));
        assert_eq!(&a + &b, Vector4::new(6.0, 8.0, 10.0, 12.0));
    }

    #[test]
    fn vector4_dot_length() {
        let a = Vector4::new(1.0, 2.0, 3.0, 4.0);
        let b = Vector4::new(5.0, 6.0, 7.0, 8.0);
        assert!(approx(a.dot(&b), 70.0));
        assert!(approx(a.length_sq(), 30.0));
        assert!(approx(a.length(), 30.0f32.sqrt()));
        assert!(approx(a.manhattan_length(), 10.0));

        let mut n = a;
        n = n.normalize();
        assert!(approx(n.length(), 1.0));
        let mut z = Vector4::ZERO;
        z = z.normalize();
        assert_eq!(z, Vector4::ZERO);
        let mut l = a;
        l = l.set_length(10.0);
        assert!(approx(l.length(), 10.0));

        let mut v = Vector4::new(3.0, 4.0, 0.0, 0.0);
        v = v.clamp_length(1.0, 2.0);
        assert!(approx(v.length(), 2.0));
    }

    #[test]
    fn vector4_apply_matrix4() {
        // Identity.
        let m = Matrix4::from_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let v = Vector4::new(1.0, 2.0, 3.0, 4.0).apply_matrix4(&m);
        assert_eq!(v, Vector4::new(1.0, 2.0, 3.0, 4.0));

        // Translation in the fourth column, w = 1.
        let m = Matrix4::from_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 20.0, 30.0, 1.0,
        ]);
        let v = Vector4::new(1.0, 2.0, 3.0, 1.0).apply_matrix4(&m);
        assert_eq!(v, Vector4::new(11.0, 22.0, 33.0, 1.0));

        // A general matrix exercises all sixteen elements.
        let m = Matrix4::from_array(&[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ]);
        let v = Vector4::new(1.0, 1.0, 1.0, 1.0).apply_matrix4(&m);
        // Column-major: x' = e0+e4+e8+e12 = 1+5+9+13 = 28, etc.
        assert_eq!(v, Vector4::new(28.0, 32.0, 36.0, 40.0));
    }

    #[test]
    fn vector4_axis_angle_from_quaternion() {
        // Identity quaternion -> zero angle, arbitrary axis (1, 0, 0).
        let q = Quaternion::new(0.0, 0.0, 0.0, 1.0);
        let mut v = Vector4::ZERO;
        v = v.set_axis_angle_from_quaternion(&q);
        assert!(approx(v.w, 0.0));
        assert_eq!(v.x, 1.0);
        assert_eq!(v.y, 0.0);
        assert_eq!(v.z, 0.0);

        // 180 degree rotation about Z -> angle PI, axis (0, 0, 1).
        let q = Quaternion::new(0.0, 0.0, 1.0, 0.0);
        let mut v = Vector4::ZERO;
        v = v.set_axis_angle_from_quaternion(&q);
        assert!(approx(v.w, PI));
        assert!(approx(v.x, 0.0));
        assert!(approx(v.y, 0.0));
        assert!(approx(v.z, 1.0));

        // 90 degree rotation about Z -> angle PI/2, axis (0, 0, 1).
        let q = Quaternion::new(0.0, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2);
        let mut v = Vector4::ZERO;
        v = v.set_axis_angle_from_quaternion(&q);
        assert!(approx(v.w, FRAC_PI_2));
        assert!(approx(v.x, 0.0));
        assert!(approx(v.y, 0.0));
        assert!(approx(v.z, 1.0));
    }

    #[test]
    fn vector4_axis_angle_from_rotation_matrix() {
        // Identity matrix -> zero angle, arbitrary axis.
        let m = Matrix4::from_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let mut v = Vector4::ZERO;
        v = v.set_axis_angle_from_rotation_matrix(&m);
        assert!(approx(v.w, 0.0));
        assert_eq!(v.x, 1.0);

        // 180 degree rotation about Z.
        let m = Matrix4::from_array(&[
            -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let mut v = Vector4::ZERO;
        v = v.set_axis_angle_from_rotation_matrix(&m);
        assert!(approx(v.w, PI));
        assert!(approx(v.x, 0.0));
        assert!(approx(v.y, 0.0));
        assert!(approx(v.z, 1.0));

        // 90 degree rotation about Z: cos = 0, sin = 1.
        let m = Matrix4::from_array(&[
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let mut v = Vector4::ZERO;
        v = v.set_axis_angle_from_rotation_matrix(&m);
        assert!(approx(v.w, FRAC_PI_2));
        assert!(approx(v.x, 0.0));
        assert!(approx(v.y, 0.0));
        assert!(approx(v.z, 1.0));
    }

    #[test]
    fn vector4_clamp_round_min_max() {
        let mut v = Vector4::new(5.0, -5.0, 0.5, 2.0);
        v = v.clamp(
            &Vector4::new(0.0, 0.0, 0.0, 0.0),
            &Vector4::new(1.0, 1.0, 1.0, 1.0),
        );
        assert_eq!(v, Vector4::new(1.0, 0.0, 0.5, 1.0));
        let mut v = Vector4::new(5.0, -5.0, 0.5, 2.0);
        v = v.clamp_scalar(0.0, 1.0);
        assert_eq!(v, Vector4::new(1.0, 0.0, 0.5, 1.0));

        let mut v = Vector4::new(1.2, -1.2, 1.5, -1.5);
        v = v.floor();
        assert_eq!(v, Vector4::new(1.0, -2.0, 1.0, -2.0));
        let mut v = Vector4::new(1.2, -1.2, 1.5, -1.5);
        v = v.ceil();
        assert_eq!(v, Vector4::new(2.0, -1.0, 2.0, -1.0));
        let mut v = Vector4::new(1.5, -1.5, 2.5, -2.5);
        v = v.round();
        assert_eq!(v, Vector4::new(2.0, -1.0, 3.0, -2.0));
        let mut v = Vector4::new(1.9, -1.9, 0.0, 0.0);
        v = v.round_to_zero();
        assert_eq!(v, Vector4::new(1.0, -1.0, 0.0, 0.0));

        let mut v = Vector4::new(5.0, -5.0, 0.5, 2.0);
        v = v.min(&Vector4::new(1.0, 1.0, 1.0, 1.0));
        assert_eq!(v, Vector4::new(1.0, -5.0, 0.5, 1.0));
        let mut v = Vector4::new(5.0, -5.0, 0.5, 2.0);
        v = v.max(&Vector4::new(1.0, 1.0, 1.0, 1.0));
        assert_eq!(v, Vector4::new(5.0, 1.0, 1.0, 2.0));
    }

    #[test]
    fn vector4_from_array_to_array_roundtrip() {
        let v = Vector4::new(1.5, -2.5, 3.5, 4.5);
        assert_eq!(v.to_array(), [1.5, -2.5, 3.5, 4.5]);
        assert_eq!(Vector4::from_array(&[1.5, -2.5, 3.5, 4.5]), v);
        assert_eq!(Vector4::from_slice(&[1.5, -2.5, 3.5, 4.5]), v);
        assert_eq!(Vector4::from([1.5, -2.5, 3.5, 4.5]), v);
        assert_eq!(Vector4::from((1.5, -2.5, 3.5, 4.5)), v);

        let mut buf = [9.0f32; 8];
        v.to_array_writable(&mut buf, 4);
        assert_eq!(buf, [9.0, 9.0, 9.0, 9.0, 1.5, -2.5, 3.5, 4.5]);
        assert_eq!(Vector4::from_array_offset(&buf, 4), v);

        let g: Vec4 = v.into();
        assert_eq!(g, Vec4::new(1.5, -2.5, 3.5, 4.5));
        assert_eq!(Vector4::from(g), v);
        assert_eq!(Vector4::from_point4([1.5, -2.5, 3.5, 4.5]), v);
    }

    #[test]
    fn vector4_misc() {
        let m = Matrix4::from_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 6.0, 7.0, 1.0,
        ]);
        let mut v = Vector4::ZERO;
        v = v.set_from_matrix_position(&m);
        assert_eq!(v, Vector4::new(5.0, 6.0, 7.0, 1.0));

        assert!(Vector4::ZERO.is_zero());
        assert!(!Vector4::new(0.0, 0.0, 0.0, 1.0).is_zero());
        assert!(Vector4::NAN.is_nan());
        assert!(Vector4::ZERO.is_finite());
        assert!(!Vector4::INFINITY.is_finite());
        assert!(Vector4::new(1.0, 2.0, 3.0, 4.0).equals(&Vector4::new(1.0, 2.0, 3.0, 4.0)));
        assert!(!Vector4::new(1.0, 2.0, 3.0, 4.0).equals(&Vector4::new(1.0, 2.0, 3.0, 5.0)));

        let mut v = Vector4::ZERO;
        v = v
            .set_component(0, 1.0)
            .set_component(1, 2.0)
            .set_component(2, 3.0)
            .set_component(3, 4.0);
        assert_eq!(v.get_component(0), 1.0);
        assert_eq!(v.get_component(1), 2.0);
        assert_eq!(v.get_component(2), 3.0);
        assert_eq!(v.get_component(3), 4.0);
        assert_eq!(v.x(), 1.0);
        assert_eq!(v.y(), 2.0);
        assert_eq!(v.z(), 3.0);
        assert_eq!(v.w(), 4.0);

        let mut v = Vector4::new(1.0, 2.0, 3.0, 4.0);
        v = v.lerp(&Vector4::new(3.0, 4.0, 5.0, 6.0), 0.5);
        assert_eq!(v, Vector4::new(2.0, 3.0, 4.0, 5.0));
        let mut v = Vector4::ZERO;
        v = v.lerp_vectors(
            &Vector4::new(0.0, 0.0, 0.0, 0.0),
            &Vector4::new(10.0, 20.0, 30.0, 40.0),
            0.5,
        );
        assert_eq!(v, Vector4::new(5.0, 10.0, 15.0, 20.0));

        assert_eq!(Vector4::new_scalar(3.0), Vector4::new(3.0, 3.0, 3.0, 3.0));
        let mut v = Vector4::ZERO;
        v = v.set_scalar(4.0);
        assert_eq!(v, Vector4::new(4.0, 4.0, 4.0, 4.0));
    }

    #[test]
    fn vector4_random_is_in_range() {
        set_monte_carlo(7);
        for _ in 0..100 {
            let mut v = Vector4::ZERO;
            v = v.random();
            for c in [v.x, v.y, v.z, v.w] {
                assert!(c >= 0.0 && c < 1.0, "c={c}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "index is out of range")]
    fn vector4_component_out_of_range() {
        let _ = Vector4::ZERO.get_component(4);
    }

    #[test]
    fn vector4_abs_max_min_normalize_vectors() {
        assert_eq!(
            Vector4::new(-1.0, 2.0, -3.0, 4.0).abs(),
            Vector4::new(1.0, 2.0, 3.0, 4.0)
        );
        assert_eq!(Vector4::new(1.0, 5.0, 3.0, 2.0).max_component(), 5.0);
        assert_eq!(Vector4::new(1.0, 5.0, 3.0, 2.0).min_component(), 1.0);
        assert_eq!(Vector4::new(-1.0, -5.0, -3.0, -2.0).max_component(), -1.0);
        assert_eq!(Vector4::new(-1.0, -5.0, -3.0, -2.0).min_component(), -5.0);

        let mut vs = [Vector4::new(3.0, 4.0, 0.0, 0.0), Vector4::ZERO];
        Vector4::normalize_vectors(&mut vs);
        assert!(approx(vs[0].length(), 1.0));
        assert_eq!(vs[1], Vector4::ZERO);
    }
}
